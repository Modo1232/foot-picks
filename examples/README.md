# Templates for `python -m footpicks today`

**The odds in `odds_example.csv` are PLACEHOLDERS that show the format. They are not real prices.**
Replace them with the odds your bookmaker shows, and the fixtures with the real ones.

- `fixtures_example.csv`: `date, league, home, away`. Team names must be spelled as in football-data.co.uk.
- `odds_example.csv`: one row per selection. A market is evaluated only if **every** selection is present
  (1X2: H, D, A; DC: 1X, 12, X2; OU1.5/OU2.5/OU3.5: O, U; BTTS: Y, N; AH-1.5/AH-0.5/AH+0.5/AH+1.5: H, A,
  where the line is the HOME handicap).

You also need history in `data/raw/` (e.g. `E0.csv` for the last 2-3 seasons, downloaded from football-data.co.uk).
