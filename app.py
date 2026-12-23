from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import data
import visuals

st.set_page_config(page_title="WT Analysis - Set Piece Analysis", page_icon="⚽", layout="wide")

ALL = "All"
EVENT_COLUMNS = ["playerName", "team_name", "opponent", "typeId", "timeMin", "timeSec"]
SHOT_COLUMNS = EVENT_COLUMNS + ["expectedGoals", "expectedGoalsOnTarget", "shotType", "isBlocked", "isSaved"]
# label, plural used in text, taker label for hovers, side options
SET_PIECES = {
    "corner": ("Corners", "corners", "Corner taker", ["Right", "Left"]),
    "freekick": ("Free Kicks", "free kicks", "Free kick taker", ["Right", "Centre", "Left"]),
    "direct": ("Direct Free Kicks", "direct free kicks", None, [ALL, "Left", "Centre", "Right"]),
    "throwin": ("Throw Ins", "throw-ins", "Throw-in taker", ["Right", "Left"]),
    "penalty": ("Penalties", "penalties", None, None),
}

st.html("""
<style>
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: #f7f4f5; }
  /* Explicit colours, so the page stays readable in dark mode or without .streamlit/config.toml. */
  :root, .stApp { color-scheme: light; }
  [data-testid="stMain"] { color: #24161c; }
  [data-testid="stMain"] :is(h1, h2, h3, label, [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"],
    [data-testid="stAlertContainer"]) :is(p, span, div), [data-testid="stMain"] :is(h1, h2, h3) { color: #24161c; }
  [data-testid="stMain"] [data-testid="stCaptionContainer"] { color: #24161c; opacity: 1; }
  [data-testid="stMain"] [role="tab"], [data-testid="stMain"] [role="tab"] p { color: #24161c !important; opacity: 1; font-weight: 600; }
  [data-testid="stMain"] [role="tab"]:hover p, [data-testid="stMain"] [role="tab"][aria-selected="true"],
  [data-testid="stMain"] [role="tab"][aria-selected="true"] p { color: #76153e !important; }
  [data-testid="stMain"] [data-testid="stSelectbox"] [role="group"], [data-testid="stMain"] [data-testid="stDateInputField"] {
    background: #ffffff !important; border: 1px solid #d8cbd0 !important; }
  [data-testid="stMain"] [data-testid="stSelectbox"] :is(input, svg), [data-testid="stMain"] [data-testid="stDateInputField"] * {
    color: #24161c !important; }
  [data-testid="stMain"] [data-testid="stButtonGroup"] button { background: #ffffff; border-color: #d8cbd0; }
  [data-testid="stMain"] [data-testid="stButtonGroup"] button p { color: #24161c !important; }
  [data-testid="stMain"] [data-testid="stButtonGroup"] button[aria-checked="true"] { background: #76153e !important; border-color: #76153e; }
  [data-testid="stMain"] [data-testid="stButtonGroup"] button[aria-checked="true"] p { color: #faac03 !important; }
  [data-testid="stMain"] [data-testid="stCheckbox"] label > span + div { background: #a8929b !important; }
  [data-testid="stMain"] [data-testid="stCheckbox"] label:has(input:checked) > span + div { background: #76153e !important; }
  [data-testid="stMain"] [data-testid="stCheckbox"] label > span + div > div { background: #ffffff !important; }
  [data-testid="stMain"] [data-testid="stTooltipIcon"] :is(button, svg, svg *) { color: #24161c !important; stroke: #24161c !important; }
  [data-testid="stHeader"] :is(button, span, svg) { color: #24161c !important; }
  [data-testid="stSidebar"] { background: #76153e; }
  [data-testid="stSidebar"] * { color: #faac03 !important; }
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { opacity: 1; }
  [data-testid="stSidebar"] button { background: #5f1032; border-color: #faac03; }
  [data-testid="stSidebar"] [data-baseweb="select"] > div { background: #5f1032 !important; border-color: #faac03 !important; }
  .hero { padding: 1.2rem 1.4rem; border-radius: 14px; background: #76153e; margin-bottom: .6rem; }
  .hero h1, .hero p { color: #faac03 !important; margin: 0; padding: 0; }
  .hero p { margin-top: .35rem; }
  .totals { display: grid; grid-template-columns: repeat(3, minmax(125px, 1fr)); gap: .75rem; margin: .2rem 0 .6rem; }
  .total { display: flex; flex-direction: column; justify-content: center; min-height: 92px; border: 1px solid #faac03;
           border-radius: 11px; background: #76153e; padding: .75rem 1rem; box-sizing: border-box; }
  .total .value { color: #faac03; font-size: 1.75rem; font-weight: 800; line-height: 1; }
  .total .label { color: #faac03; font-size: .82rem; font-weight: 650; margin-top: .5rem; }
  [data-testid="stDataFrame"] { border: 1px solid #d8cbd0; border-radius: 8px; }
</style>
""")

if getattr(data, "VERSION", 1) != 2:
    st.error("The dashboard files are from different versions. Upload app.py, data.py and visuals.py together, then reboot the app.")
    st.stop()

# Only the open tab is rendered, and Streamlit forgets widgets that are not rendered.
# Re-assigning each filter keeps selections when moving between tabs.
for state_key in list(st.session_state):
    if str(state_key).startswith("f_"):
        st.session_state[state_key] = st.session_state[state_key]


@st.cache_data(show_spinner="Loading set pieces…", max_entries=4)
def load(code: str, modified: float) -> dict:
    """`modified` refreshes the cache whenever the season log is rebuilt."""
    return data.build(code)


def choose(label: str, options: list, key: str, container=st, **kwargs):
    """Select box that falls back to its first option when an earlier choice is no longer available."""
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]
    return container.selectbox(label, options, key=key, **kwargs)


def scope_filters(season: dict, code: str, by_team: bool):
    """Team, opponent, match and date filters, shared by the set piece tabs underneath."""
    prefix = f"f_{code}_{'team' if by_team else 'opp'}"
    main_column, other_column = ("team_name", "opponent") if by_team else ("opponent", "team_name")
    every = pd.concat([*season["events"].values(), season["shots"]])
    col1, col2, col3, col4 = st.columns([1.1, 1.1, 1.6, 1.1])

    everyone = "All teams"
    main = choose("Team" if by_team else "Opponent (defending)", [everyone] + season["teams"], f"{prefix}_main", col1)
    date_key = f"{prefix}_dates"
    st.session_state.setdefault(date_key, (season["start"], season["end"]))
    dates = col4.date_input("Date range", key=date_key, min_value=season["start"], max_value=season["end"],
                            format="DD/MM/YYYY")
    if not isinstance(dates, (tuple, list)) or len(dates) != 2:
        st.info("Choose an end date to finish setting the date range.")
        st.stop()
    first, last = pd.Timestamp(dates[0]), pd.Timestamp(dates[1])

    def in_scope(frame: pd.DataFrame) -> pd.Series:
        keep = frame["date"].between(first, last)
        return keep & frame[main_column].eq(main) if main != everyone else keep

    every = every[in_scope(every)]
    others = sorted(every[other_column].dropna().unique())
    other = choose("Opponent" if by_team else "Attacking team", [everyone] + others, f"{prefix}_other", col2)
    if other != everyone:
        every = every[every[other_column].eq(other)]
    matches = every[["match_id", "match", "date"]].drop_duplicates("match_id").sort_values(["date", "match"])
    labels = dict(zip(matches["match_id"], matches["match"]))
    match = choose("Match", [ALL] + list(labels), f"{prefix}_match", col3,
                   format_func=lambda m: "All matches" if m == ALL else labels.get(m, m))

    def apply(frame: pd.DataFrame) -> pd.DataFrame:
        keep = in_scope(frame)
        if other != everyone:
            keep &= frame[other_column].eq(other)
        if match != ALL:
            keep &= frame["match_id"].eq(match)
        return frame[keep]

    attack = main if by_team else other
    defence = other if by_team else main
    parts = []
    if attack != everyone:
        parts.append(attack)
    if defence != everyone:
        parts.append(f"against {defence}")
    events = {kind: apply(frame) for kind, frame in season["events"].items()}
    return apply(season["shots"]), events, " ".join(parts) or everyone, prefix, attack == everyone


def summary_boxes(shots: pd.DataFrame) -> None:
    per_shot = f"{shots['expectedGoals'].sum() / len(shots):.2f}" if len(shots) else "–"
    boxes = [("xG per Shot", per_shot), ("Shots", len(shots)), ("Goals", int(shots["typeId"].eq("Goal").sum()))]
    st.html('<div class="totals">' + "".join(
        f'<div class="total"><div class="value">{value}</div><div class="label">{label}</div></div>'
        for label, value in boxes) + "</div>")


def chart(figure, key: str) -> None:
    st.plotly_chart(figure, theme=None, width="stretch", key=key, config=visuals.CONFIG)


def event_table(events: pd.DataFrame) -> None:
    table = events[EVENT_COLUMNS].rename(columns={"opponent": "Opponent"})
    st.dataframe(table.astype({"timeMin": int, "timeSec": int}), hide_index=True, width="stretch")


def shot_table(shots: pd.DataFrame) -> None:
    table = shots.copy()
    blocked = table["isBlocked"].eq(1)
    # The logs have no isSaved column: a saved attempt is one that was not blocked.
    table["isSaved"] = (table["typeId"].eq("Attempt Saved") & ~blocked).map({True: "Yes", False: "No"})
    table["isBlocked"] = blocked.map({True: "Yes", False: "No"})
    table = table[SHOT_COLUMNS].rename(columns={"opponent": "Opponent"}).astype({"timeMin": int, "timeSec": int})
    number = st.column_config.NumberColumn(format="%.3f")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"expectedGoals": number, "expectedGoalsOnTarget": number})


def shot_visuals(shots: pd.DataFrame, title: str, taker_label: str | None, key: str) -> None:
    left, right = st.columns(2, gap="medium")
    with left:
        chart(visuals.shot_map(shots, f"Shot Locations - {title}", taker_label), f"{key}_shots")
    with right:
        figure = visuals.goal_map(shots, f"Goal Location - {title}", taker_label)
        if figure is None:
            st.info("No shots on target to place in the goal for these filters.")
        else:
            chart(figure, f"{key}_goal")


def set_piece_view(kind: str, events: pd.DataFrame | None, shots: pd.DataFrame, scope: str, prefix: str,
                   show_team: bool) -> None:
    heading, plural, taker_label, sides = SET_PIECES[kind]
    shots = shots[shots["kind"].eq(kind)]
    key = f"{prefix}_{kind}"
    col1, col2 = st.columns([1, 1])
    if kind == "corner":
        st.session_state.setdefault(f"{key}_swing", ALL)
    if kind == "freekick":
        st.session_state.setdefault(f"{key}_foot", ALL)
    side = None
    if sides:
        st.session_state.setdefault(f"{key}_side", sides[0])
        side = col1.segmented_control("Taken from", sides, key=f"{key}_side", required=True)
    source = shots[["taker", "team_name"]]
    if events is not None:
        source = pd.concat([source, events[["playerName", "team_name"]].rename(columns={"playerName": "taker"})])
    takers = sorted(source.dropna().drop_duplicates().itertuples(index=False, name=None))
    player = choose("Player (taker)", [ALL] + takers, f"{key}_player", col2 if sides else col1,
                    format_func=lambda p: "All players" if p == ALL else f"{p[0]} ({p[1]})" if show_team else p[0])

    swing = ALL
    if kind == "corner":
        swing = st.segmented_control("Delivery", [ALL, "Inswinger", "Outswinger"], key=f"{key}_swing", required=True)

    foot = ALL
    if kind == "freekick":
        foot = st.segmented_control("Foot (deliveries into the box only)", [ALL, "Left Foot", "Right Foot"],
                                    key=f"{key}_foot", required=True)
        if foot == ALL:
            st.caption("Left Foot and Right Foot only include deliveries into the box. All also includes short free kicks.")
        else:
            st.info(f"**{foot}: deliveries into the box only.** Short free kicks are not included. A delivery counts if it is "
                    "a cross, or travels at least 15 metres and ends in the penalty area.")

    unlinked = int(shots["side"].isna().sum())
    if side and side != ALL:
        shots = shots[shots["side"].eq(side)]
        events = events[events["side"].eq(side)] if events is not None else None
    if player != ALL:
        shots = shots[shots["taker"].eq(player[0]) & shots["team_name"].eq(player[1])]
        if events is not None:
            events = events[events["playerName"].eq(player[0]) & events["team_name"].eq(player[1])]

    unknown = int(events["swing"].eq("").sum()) if kind == "corner" else 0
    if swing != ALL:
        shots = shots[shots["swing"].eq(swing)]
        events = events[events["swing"].eq(swing)]

    box = events[events["into_box"]] if kind == "freekick" else None
    if foot != ALL:
        shots = shots[shots["foot"].eq(foot.split()[0])]
        events = box[box["foot"].eq(foot.split()[0])]

    place = {"Right": " from the right", "Left": " from the left", "Centre": " from the centre"}.get(side, "")
    title = f"{scope}{place}" + (f" - {player[0]}" if player != ALL else "")
    if swing != ALL:
        title += f" - {swing}s"
    if foot != ALL:
        title += f" - {foot}, into the box"
    summary_boxes(shots)

    if events is not None:
        _, middle, _ = st.columns([1, 5, 1])
        with middle:
            if events.empty:
                st.info(f"No {plural} match these filters.")
            else:
                chart(visuals.comet_map(events, f"{len(events):,} {heading} - {title}"), f"{key}_lines")
                if kind == "throwin":
                    st.caption("Only throw-ins taken in the final third are included, along with the shots they led to.")
                if unknown:
                    st.caption(f"{unknown:,} corners in this selection have no foot or swing recorded by Opta, mostly short "
                               "corners. They only appear when Delivery is set to All.")
                if kind == "freekick":
                    source = box["foot_source"].value_counts()
                    st.caption(f"{len(box):,} free kicks in this selection were played into the box, before any foot filter. "
                               f"The foot was recorded by Opta for {source.get('Opta', 0):,}, taken from the player's usual "
                               f"foot for {source.get('Usual foot', 0):,}, and unknown for {source.get('', 0):,}.")
                success = st.toggle("Show success rate in each zone", key=f"{key}_success",
                                    help=f"Off: share of all {plural} ending in each zone. "
                                         f"On: percentage of the {plural} ending in that zone that were successful.")
                label = "Success Rate by End Zone" if success else "Share by End Zone"
                chart(visuals.zone_map(events, side, "success" if success else "share", f"{label} - {title}"),
                      f"{key}_zones")

    if shots.empty:
        st.info(f"No shots from {plural} match these filters.")
    elif kind == "penalty":
        _, middle, _ = st.columns([1, 5, 1])
        with middle:
            chart(visuals.goal_map(shots, f"Goal Location - {title}", None, ("On Target", "Blocked", "Miss", "Post", "Goal")),
                  f"{key}_goal")
    else:
        shot_visuals(shots, title, taker_label, key)
    if unlinked and kind in ("corner", "freekick", "throwin"):
        st.caption(f"{unlinked} shot{'s' if unlinked > 1 else ''} in this selection had no {taker_label.removesuffix(' taker').lower()} "
                   f"by the same team in the previous {data.MAX_TAKER_GAP} seconds, so the side and taker are unknown "
                   "and not counted here.")

    if events is not None:
        st.subheader(heading)
        event_table(events)
    st.subheader("Shots")
    shot_table(shots)


with st.sidebar:
    st.title("⚽ Set Piece Analysis")
    st.caption("WT Analysis")
    if len(data.COMPETITIONS) > 1:
        competition = st.selectbox("Competition", list(data.COMPETITIONS), key="f_competition")
    else:
        competition = next(iter(data.COMPETITIONS))
        st.markdown(f"**{competition}**")

code = data.COMPETITIONS[competition]
if not data.log_path(code).exists():
    st.error(f"Data file not found: data/{data.log_path(code).name}")
    st.stop()
# Include data.py in the key so a code update never reuses an older cached result.
season = load(code, max(data.log_path(code).stat().st_mtime, Path(data.__file__).stat().st_mtime))
if not season.get("has_free_kick_foot"):
    st.warning("The data file has no foot data for free kicks, so the Left Foot and Right Foot filters are empty.")
if season.get("missing_free_kicks"):
    st.warning(f"{season['missing_free_kicks']} matches in the data file have no free kicks marked, so the Free Kicks tab is incomplete.")

with st.sidebar:
    st.caption(f"Matches from {season['start']:%d %b %Y} to {season['end']:%d %b %Y}")

st.html(f'<div class="hero"><h1>Set Piece Analysis</h1><p>{competition} | '
        "Every pitch is shown from the attacking team's point of view</p></div>")

perspectives = st.tabs(["By Team", "By Opponent"], key="f_perspective", on_change="rerun")
for tab, by_team in zip(perspectives, (True, False)):
    if not tab.open:
        continue
    with tab:
        all_shots, all_events, scope, prefix, show_team = scope_filters(season, code, by_team)
        views = st.tabs([v[0] for v in SET_PIECES.values()], key=f"f_{'team' if by_team else 'opp'}_view",
                        on_change="rerun")
        for view, kind in zip(views, SET_PIECES):
            if view.open:
                with view:
                    set_piece_view(kind, all_events.get(kind), all_shots, scope, prefix, show_team)
