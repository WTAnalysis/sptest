"""Plotly pitches styled to match the Player Data Dashboard, with hover details."""
from __future__ import annotations

import ast
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data import zone_summary, zones_for

PITCH = "#f5f6fc"
FACE = "#381d54"
LINE = "black"
TEXT = "white"
OUTCOME_COLOURS = {"On Target": "blue", "Blocked": "orange", "Miss": "red", "Post": "purple", "Goal": "green"}
# One unit of x is 1.05m and one unit of y is 0.68m on an Opta 100 x 100 pitch.
RATIO = 1.05 / 0.68
RADIUS_Y, RADIUS_X = 9.15 / 0.68, 9.15 / 1.05
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}


def _base(title: str, height: int) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title={"text": escape(title), "x": 0.5, "xanchor": "center", "font": {"color": TEXT, "size": 17}},
        paper_bgcolor=FACE, plot_bgcolor=PITCH, height=height, hovermode="closest", dragmode=False,
        margin={"l": 12, "r": 12, "t": 52, "b": 46}, font={"color": "black"},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.01, "yanchor": "top",
                "font": {"color": TEXT, "size": 13}, "itemsizing": "constant"},
        hoverlabel={"bgcolor": "white", "font": {"color": "black", "size": 13}},
    )
    return fig


def half_pitch(title: str, height: int = 720) -> go.Figure:
    """Vertical attacking half: pitch y runs right-to-left across, pitch x runs up the screen."""
    fig = _base(title, height)
    line = {"color": LINE, "width": 2}

    def rect(x0, x1, y0, y1):
        fig.add_shape(type="rect", x0=y0, x1=y1, y0=x0, y1=x1, line=line, layer="below")

    rect(50, 100, 0, 100)
    rect(83, 100, 21.1, 78.9)
    rect(94.2, 100, 36.8, 63.2)
    rect(100, 102, 45.2, 54.8)
    half_circle = np.linspace(0, np.pi, 40)
    edge = np.arcsin((88.5 - 83) / RADIUS_X)
    arc = np.linspace(np.pi + edge, 2 * np.pi - edge, 30)
    for angles, centre in ((half_circle, 50), (arc, 88.5)):
        points = [f"{50 + RADIUS_Y * np.cos(a):.3f},{centre + RADIUS_X * np.sin(a):.3f}" for a in angles]
        fig.add_shape(type="path", path="M " + " L ".join(points), line=line, layer="below")
    for spot in (50, 88.5):
        fig.add_shape(type="circle", x0=49.4, x1=50.6, y0=spot - 0.39, y1=spot + 0.39,
                      fillcolor=LINE, line=line, layer="below")
    fig.update_xaxes(range=[103, -3], visible=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(range=[49, 107], visible=False, scaleanchor="x", scaleratio=RATIO,
                     constrain="domain", fixedrange=True)
    return fig


def _when(df: pd.DataFrame) -> pd.Series:
    return (df["timeMin"].astype(int).astype(str) + ":" + df["timeSec"].astype(int).astype(str).str.zfill(2)
            + " | " + df["match"].map(escape))


def _goal_difference(df: pd.DataFrame) -> pd.Series:
    """Goal difference just before the action, from the point of view of the team taking it."""
    value = pd.to_numeric(df["game_state_before"], errors="coerce")
    return "<br>Goal Difference At Time: " + value.map(
        lambda v: "Unknown" if pd.isna(v) else f"{int(v):+d}" if v else "0").astype(object)


def _swing(df: pd.DataFrame, label: str = "") -> pd.Series:
    """Hover line such as 'Inswinger (left foot)' or 'Left foot (recorded by Opta)', blank where there is none."""
    swing, foot, source = (df[c].fillna("").astype(object) for c in ("swing", "foot", "foot_source"))
    corner = ("<br>" + label + swing + " (" + foot.str.lower() + " foot)").where(swing.ne(""), "")
    basis = source.map({"Opta": "recorded by Opta", "Usual foot": "player's usual foot"}).fillna("").astype(object)
    return corner + ("<br>" + foot + " foot delivery (" + basis + ")").where(source.ne(""), "")


def comet_map(events: pd.DataFrame, title: str) -> go.Figure:
    fig = half_pitch(title)
    steps = 10
    fade = float(np.clip((150 / max(len(events), 1)) ** 0.5, 0.25, 1))  # keep busy maps readable
    for outcome, colour in (("Unsuccessful", "red"), ("Successful", "green")):
        group = events[events["outcome"].eq(outcome)]
        if group.empty:
            continue
        start = group[["y", "x"]].to_numpy()
        end = group[["end_y", "end_x"]].to_numpy()
        for i in range(steps):
            a, b = start + (end - start) * i / steps, start + (end - start) * (i + 1) / steps
            gap = np.full(len(group), np.nan)
            fig.add_trace(go.Scatter(
                x=np.column_stack([a[:, 0], b[:, 0], gap]).ravel(),
                y=np.column_stack([a[:, 1], b[:, 1], gap]).ravel(),
                mode="lines", line={"color": colour, "width": 0.6 + 1.8 * i / (steps - 1)},
                opacity=(0.10 + 0.90 * i / (steps - 1)) * fade, hoverinfo="skip", showlegend=False,
                legendgroup=outcome,
            ))
        text = ("<b>" + group["playerName"].map(lambda n: escape(str(n))) + "</b><br>" + outcome
                + _swing(group) + _goal_difference(group) + "<br>" + _when(group))
        fig.add_trace(go.Scatter(
            x=end[:, 0], y=end[:, 1], mode="markers", name=f"{outcome} ({len(group)})", legendgroup=outcome,
            marker={"color": colour, "size": 5, "opacity": max(fade, 0.4)},
            text=text, hovertemplate="%{text}<extra></extra>",
        ))
    return fig


def zone_map(events: pd.DataFrame, side: str, metric: str, title: str) -> go.Figure:
    """metric: 'share' (% of deliveries ending in the zone) or 'success' (% successful there)."""
    fig = half_pitch(title)
    for outcome, colour in (("Unsuccessful", "red"), ("Successful", "green")):
        group = events[events["outcome"].eq(outcome)]
        fig.add_trace(go.Scatter(
            x=group["end_y"], y=group["end_x"], mode="markers", name=outcome, hoverinfo="skip",
            marker={"color": colour, "size": 6, "opacity": float(np.clip(40 / max(len(events), 1), 0.45, 0.7))},
        ))
    summary = zone_summary(events, side)
    spots = {"out": (104.5, 50), "other": (65, 50)}
    for zone in zones_for(side):
        fig.add_shape(type="rect", x0=zone["y0"], x1=zone["y1"], y0=zone["x0"], y1=zone["x1"],
                      line={"color": FACE, "width": 2, "dash": "dot"}, layer="below")
        spots[zone["key"]] = ((zone["x0"] + zone["x1"]) / 2, (zone["y0"] + zone["y1"]) / 2)
    for key, row in summary.iterrows():
        x, y = spots[key]
        value = "–" if pd.isna(row[metric]) else f"{row[metric]:.1f}%"
        small = key.startswith("six")
        name = row["name"].replace("6 Yard ", "6 Yard<br>") if small else row["name"]
        success = "–" if pd.isna(row["success"]) else f"{row['success']:.1f}%"
        separator = " " if key == "out" else "<br>"
        fig.add_annotation(
            x=y, y=x, text=f"{name}{separator}<b>{value}</b>", showarrow=False,
            font={"color": "black", "size": 10 if small else 13},
            bgcolor="rgba(245,246,252,0.82)", borderpad=1,
            hovertext=f"<b>{row['name']}</b><br>{int(row['count'])} of {len(events)} ({row['share']:.1f}%)"
                      f"<br>Successful: {int(row['won'])} ({success})",
            hoverlabel={"bgcolor": "white", "font": {"color": "black"}},
        )
    return fig


def _shot_text(shots: pd.DataFrame, taker_label: str | None) -> pd.Series:
    text = ("<b>" + shots["playerName"].map(lambda n: escape(str(n))) + "</b>"
            + "<br>xG: " + shots["expectedGoals"].map("{:.2f}".format)
            + "<br>Outcome: " + shots["result"])
    if taker_label:
        text += f"<br>{taker_label}: " + shots["taker"].map(lambda n: escape(str(n)))
    return text + _swing(shots, "Corner: ") + _goal_difference(shots) + "<br>" + _when(shots)


def shot_map(shots: pd.DataFrame, title: str, taker_label: str | None, height: int = 600) -> go.Figure:
    fig = half_pitch(title, height)
    for result, colour in OUTCOME_COLOURS.items():
        group = shots[shots["result"].eq(result)]
        fig.add_trace(go.Scatter(
            x=group["y"], y=group["x"], mode="markers", name=f"{result} ({len(group)})", showlegend=True,
            marker={"symbol": "circle", "color": "rgba(0,0,0,0)",
                    "size": np.sqrt(group["expectedGoals"] * 1000).clip(lower=5),
                    "line": {"color": colour, "width": 1.8}},
            text=_shot_text(group, taker_label), hovertemplate="%{text}<extra></extra>",
        ))
    return fig


def _parse_goal(value) -> tuple[float, float]:
    """Goal-mouth position: posts at x = 0 and 2, bar at 0.66.

    Off-target shots are stored zoomed out so they fit the goal graphic; dividing by
    zoomRatio returns them to their real position relative to the frame.
    """
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            value = None
    if not isinstance(value, dict) or value.get("x") is None or value.get("y") is None:
        return np.nan, np.nan
    zoom = value.get("zoomRatio") or 1
    return 1 + (value["x"] - 1) / zoom, value["y"] / zoom


def goal_map(shots: pd.DataFrame, title: str, taker_label: str | None,
             results: tuple[str, ...] = ("On Target", "Goal"), height: int = 600) -> go.Figure | None:
    """Shot placement in the goal, or None when there is nothing to show."""
    shots = shots[shots["result"].isin(results)].copy()
    placed = [_parse_goal(v) for v in shots["onGoalShot"]]
    shots["goal_x"], shots["goal_y"] = [p[0] for p in placed], [p[1] for p in placed]
    shots = shots.dropna(subset=["goal_x", "goal_y"])
    if shots.empty:
        return None
    fig = _base(title, height)
    for x in np.arange(0.2, 1.9, 0.2):
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=0.66, line={"color": "grey", "width": 0.6}, layer="below")
    for y in np.arange(1, 8) * 0.0825:
        fig.add_shape(type="line", x0=0, x1=2, y0=y, y1=y, line={"color": "grey", "width": 0.6}, layer="below")
    for x0, x1, y0, y1 in ((0, 0, 0, 0.66), (2, 2, 0, 0.66), (0, 2, 0.66, 0.66)):
        fig.add_shape(type="line", x0=x0, x1=x1, y0=y0, y1=y1, line={"color": "black", "width": 5}, layer="below")
    for result in results:
        group = shots[shots["result"].eq(result)]
        goal = result == "Goal"
        # Off-target shots have no xGOT, so size them by xG instead.
        size_by = group["expectedGoalsOnTarget"].where(group["expectedGoalsOnTarget"].gt(0), group["expectedGoals"])
        fig.add_trace(go.Scatter(
            x=group["goal_x"], y=group["goal_y"], mode="markers", name=f"{result} ({len(group)})", showlegend=True,
            marker={"symbol": "circle", "color": "green" if goal else "rgba(0,0,0,0)",
                    "size": np.sqrt(size_by.clip(lower=0.01) * 800).clip(lower=6), "opacity": 0.85,
                    "line": {"color": FACE if goal else OUTCOME_COLOURS[result], "width": 1.8}},
            text=_shot_text(group, taker_label) + "<br>xGOT: " + group["expectedGoalsOnTarget"].map("{:.2f}".format),
            hovertemplate="%{text}<extra></extra>",
        ))
    fig.update_xaxes(range=[min(-0.5, shots["goal_x"].min() - 0.2), max(2.5, shots["goal_x"].max() + 0.2)],
                     visible=False, fixedrange=True, constrain="domain")
    fig.update_yaxes(range=[-0.2, max(1.5, shots["goal_y"].max() + 0.2)], visible=False, fixedrange=True,
                     scaleanchor="x", scaleratio=1, constrain="domain")
    return fig
