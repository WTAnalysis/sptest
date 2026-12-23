# Set Piece Analysis

A Streamlit dashboard for Scottish Premiership 2026/27 set pieces, by WT Analysis.

It covers corners, free kicks, direct free kicks, throw-ins and penalties, either taken by a team or faced by an
opponent. Each view has delivery maps, end zones, shot locations, goal placement and tables, with filters for team,
opponent, match, date and player.

## Run it locally

Needs Python 3.12 or later.

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create an app from this repository.
2. Set the main file to `app.py`.
3. Under Advanced settings, choose Python 3.12.

## Notes

- The data file is `data/SCO1_2627_PAR.parquet`.
- An inswinger is taken with the foot opposite to the side of the corner. Some corners, mostly short, have no foot or
  swing recorded.
- The free kick foot filters only cover deliveries into the box. Where Opta has not recorded the foot, the player's usual
  foot is used.
- Only throw-ins taken in the final third are shown.
- Every pitch is shown from the attacking team's point of view.
- A shot is credited to the most recent corner, free kick or throw-in by the same team in the same match. Shots more
  than 60 seconds after it are left out, because the taker is unknown.
- `isSaved` is `Yes` for a saved attempt that was not blocked.
- Own goals are not counted as shots or goals.
