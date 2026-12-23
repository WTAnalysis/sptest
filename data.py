"""Load season match logs and turn them into set piece events and shots."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = Path(__file__).resolve().parent / "data"
COMPETITIONS = {
    "Scottish Premiership 2026/27": "SCO1_2627",
}

SHOT_TYPES = ["Goal", "Miss", "Post", "Attempt Saved"]
SITUATIONS = {  # value in the parquet's `situation` column -> set piece
    "FromCorner": "corner", "SetPiece": "freekick", "ThrowInSetPiece": "throwin",
    "FreeKick": "direct", "Penalty": "penalty",
}
MIN_THROW_X = 66.6  # only throw-ins in the final third are shown
VERSION = 2  # app.py checks this, so files from different versions are not mixed
MAX_TAKER_GAP = 60  # seconds between a set piece and a shot credited to it

COLUMNS = [
    "match_id", "date", "Home_Team", "Away_Team", "team_name", "opponent", "playerName",
    "typeId", "outcome", "timeMin", "timeSec", "x", "y", "end_x", "end_y", "corner", "freekick",
    "throwin", "situation", "shotblocked", "isBlocked", "shotType", "expectedGoals",
    "expectedGoalsOnTarget", "onGoalShot", "leftfoot", "rightfoot", "game_state_before",
]


def log_path(code: str) -> Path:
    return DATA_DIR / f"{code}_PAR.parquet"


def wide_side(y: pd.Series) -> np.ndarray:
    """Corners and throw-ins: y near 0 is the attacking right, near 100 the left."""
    return np.where(y < 50, "Right", "Left")


def third_side(y: pd.Series) -> np.ndarray:
    return np.select([y < 33.3, y <= 66.6], ["Right", "Centre"], "Left")


def shot_outcome(shots: pd.DataFrame) -> np.ndarray:
    saved = shots["typeId"].eq("Attempt Saved")
    blocked = shots["shotblocked"].eq(1)
    return np.select(
        [shots["typeId"].eq("Goal"), shots["typeId"].eq("Miss"), shots["typeId"].eq("Post"), saved & blocked],
        ["Goal", "Miss", "Post", "Blocked"], "On Target",
    )


def add_swing(corners: pd.DataFrame) -> pd.DataFrame:
    """Add `swing` and `foot`. A foot on the opposite side to the corner swings the ball in.

    Opta leaves the foot blank on many corners. Those use Opta's own inswinger or
    outswinger tag (`opta_swing`), which also tells us the foot.
    """
    right = corners["side"].eq("Right")
    foot = pd.Series(np.select([corners["rightfoot"].eq(1), corners["leftfoot"].eq(1)], ["Right", "Left"], ""),
                     index=corners.index)
    swing = pd.Series(np.where(foot.eq("Right") == right, "Outswinger", "Inswinger"), index=corners.index)
    swing = swing.where(foot.ne(""), corners["opta_swing"].fillna(""))
    from_tag = pd.Series(np.where(swing.eq("Outswinger") == right, "Right", "Left"), index=corners.index)
    corners["swing"] = swing
    corners["foot"] = foot.where(foot.ne("") | swing.eq(""), from_tag)
    return corners


def link_takers(shots: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """Attach the most recent earlier delivery by the same team in the same match."""
    linked = pd.merge_asof(
        shots.sort_values("pos"),
        deliveries[["pos", "match_id", "team_name", "playerName", "side", "swing", "foot", "foot_source", "x", "clock"]]
        .rename(columns={"playerName": "taker", "clock": "taken_at", "x": "taken_x"}).sort_values("pos"),
        on="pos", by=["match_id", "team_name"], allow_exact_matches=False,
    )
    stale = ~(linked["clock"] - linked["taken_at"]).between(0, MAX_TAKER_GAP)
    linked.loc[stale, ["taker", "side", "swing", "foot", "foot_source", "taken_x"]] = None
    return linked.drop(columns="taken_at")


def build(code: str) -> dict:
    # The prepared file has corner swing and free kick foot columns. A full season log does not, but still loads.
    path = log_path(code)
    prepared = ["opta_swing", "into_box", "fk_foot", "fk_foot_source"]
    extra = [c for c in prepared if c in pq.read_schema(path).names]
    df = pd.read_parquet(path, columns=COLUMNS + extra).reindex(columns=COLUMNS + prepared)
    df["into_box"] = df["into_box"].eq(True)
    df[["fk_foot", "fk_foot_source"]] = df[["fk_foot", "fk_foot_source"]].astype(object).fillna("")
    df["pos"] = np.arange(len(df))  # file order is event order within each match
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df["match_id"] = df["match_id"].astype(str)
    for column in ("team_name", "opponent", "playerName"):
        df[column] = df[column].astype(object).where(df[column].notna(), None)
    df["swing"] = df["foot"] = df["foot_source"] = ""  # filled in for corners and free kicks
    df["clock"] = df["timeMin"] * 60 + df["timeSec"]
    df["match"] = df["Home_Team"] + " v " + df["Away_Team"] + " (" + df["date"].dt.strftime("%d %b %Y") + ")"

    passes = df[df["typeId"].eq("Pass")]
    corners = passes[passes["corner"].eq(1)].copy()
    corners["side"] = wide_side(corners["y"])
    corners = add_swing(corners)
    throws = passes[passes["throwin"].eq(1)].copy()
    throws["side"] = wide_side(throws["y"])
    kicks = passes[passes["freekick"].eq(1)].copy()
    kicks["side"] = third_side(kicks["y"])
    kicks["foot"], kicks["foot_source"] = kicks["fk_foot"], kicks["fk_foot_source"]

    shots = df[df["typeId"].isin(SHOT_TYPES) & df["situation"].isin(SITUATIONS)].copy()
    shots["kind"] = shots["situation"].map(SITUATIONS)
    deliveries_only = ["swing", "foot", "foot_source"]  # these describe the delivery, so linking adds them
    shots["result"] = shot_outcome(shots)
    for column in ("expectedGoals", "expectedGoalsOnTarget"):
        shots[column] = pd.to_numeric(shots[column], errors="coerce").fillna(0)

    own = shots[shots["kind"].isin(["direct", "penalty"])].copy()
    own["side"] = third_side(own["y"])
    own["taker"] = own["playerName"]
    # A rebound from a direct free kick is tagged SetPiece; its taker is whoever hit the free kick.
    free_kick_sources = pd.concat([kicks, own[own["kind"].eq("direct")]])
    sources = {"corner": corners, "freekick": free_kick_sources, "throwin": throws}
    linked = pd.concat([link_takers(shots[shots["kind"].eq(kind)].drop(columns=deliveries_only), source)
                        for kind, source in sources.items()])
    # Shots follow their throw-in: drop those from throws outside the final third.
    linked = linked[~(linked["kind"].eq("throwin") & linked["taken_x"].lt(MIN_THROW_X))]

    return {
        "events": {"corner": corners, "freekick": kicks[kicks["x"].gt(50)], "throwin": throws[throws["x"].ge(MIN_THROW_X)]},
        "shots": pd.concat([linked, own], ignore_index=True).sort_values("pos"),
        "teams": sorted(df["team_name"].dropna().unique()),
        "start": df["date"].min().date(),
        "end": df["date"].max().date(),
        "has_free_kick_foot": "fk_foot" in extra,
        "missing_free_kicks": int(passes.groupby("match_id")["freekick"].sum().eq(0).sum()),
    }


# --- Zones -------------------------------------------------------------------
# (key, x0, x1, y0, y1) for a delivery from the attacking right; mirrored for the left.
ZONES = [
    ("short", 75, 100, 0, 21.1),
    ("edge", 75, 83, 21.1, 78.9),
    ("box_near", 83, 100, 21.1, 36.8),
    ("box_centre", 83, 94.2, 36.8, 63.2),
    ("box_far", 83, 100, 63.2, 78.9),
    ("six_near", 94.2, 100, 36.8, 45.6),
    ("six_centre", 94.2, 100, 45.6, 54.4),
    ("six_far", 94.2, 100, 54.4, 63.2),
]
ZONE_NAMES = {
    "short": "Short", "edge": "Edge", "box_near": "Box Near Post", "box_centre": "Box Centre",
    "box_far": "Box Far Post", "six_near": "6 Yard Near Post", "six_centre": "6 Yard Centre",
    "six_far": "6 Yard Far Post", "out": "Out of Play", "other": "Other",
}
CENTRE_NAMES = ZONE_NAMES | {
    "short": "Wide Right", "wide_left": "Wide Left", "box_near": "Box Right Post", "box_far": "Box Left Post",
    "six_near": "6 Yard Right Post", "six_far": "6 Yard Left Post",
}


def zones_for(side: str) -> list[dict]:
    """Zone rectangles in real pitch coordinates, with names that suit the side of delivery."""
    names = CENTRE_NAMES if side == "Centre" else ZONE_NAMES
    boxes = ZONES + ([("wide_left", 75, 100, 78.9, 100)] if side == "Centre" else [])
    zones = []
    for key, x0, x1, y0, y1 in boxes:
        if side == "Left":
            y0, y1 = 100 - y1, 100 - y0
        zones.append({"key": key, "name": names[key], "x0": x0, "x1": x1, "y0": y0, "y1": y1})
    return zones


def classify_zones(events: pd.DataFrame, side: str) -> pd.Series:
    x = events["end_x"]
    y = 100 - events["end_y"] if side == "Left" else events["end_y"]
    middle = y.between(36.8, 63.2)
    six = x.gt(94.2) & middle
    rules = [
        (x.ge(100), "out"),
        (six & y.lt(45.6), "six_near"),
        (six & y.le(54.4), "six_centre"),
        (six, "six_far"),
        (x.gt(83) & middle, "box_centre"),
        (x.gt(83) & y.between(21.1, 36.8), "box_near"),
        (x.gt(83) & y.between(63.2, 78.9), "box_far"),
        (x.gt(75) & y.between(21.1, 78.9), "edge"),
        (x.gt(75) & y.lt(21.1), "short"),
    ]
    if side == "Centre":
        rules.append((x.gt(75) & y.gt(78.9), "wide_left"))
    return pd.Series(np.select([r[0] for r in rules], [r[1] for r in rules], "other"), index=events.index)


def zone_summary(events: pd.DataFrame, side: str) -> pd.DataFrame:
    """Count, share of all deliveries (%) and success rate (%) for every zone."""
    names = CENTRE_NAMES if side == "Centre" else ZONE_NAMES
    keys = [z["key"] for z in zones_for(side)] + ["out", "other"]
    zone = classify_zones(events, side)
    won = events["outcome"].eq("Successful")
    out = pd.DataFrame({"count": zone.value_counts(), "won": won.groupby(zone).sum()}).reindex(keys).fillna(0)
    out["share"] = out["count"] / max(len(events), 1) * 100
    out["success"] = out["won"] / out["count"].replace(0, np.nan) * 100
    out["name"] = [names[k] for k in keys]
    return out
