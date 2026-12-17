# foot-picks

**An honest football betting model in Python**: Dixon-Coles, Elo and calibrated machine learning,
margin-free value detection, and risk-managed singles and accumulators (combos).

> **This project makes no promise of profit.** It is a data-science and quantitative-finance portfolio
> project. It **never places a bet**: it prints analyses and you decide, or better, you don't.
> On every dataset tested so far (synthetic, see below), **the strategy loses money, and accumulators lose the most**.
> Betting involves a real risk of loss. Only stake money you can afford to lose entirely. 18+.
> France: *Joueurs Info Service* 09 74 75 13 13.

---

## Quickstart (no API key, no download)

```bash
pip install -r requirements.txt && pip install -e .
python -m footpicks demo            # synthetic league: honest backtest + tickets for the last round
python -m footpicks auto --demo     # the daily automatic run, on the synthetic league
python -m pytest                    # 32 tests, including anti-leakage tests
```

The demo writes [`reports/demo_backtest.md`](reports/demo_backtest.md),
[`reports/demo_tickets.md`](reports/demo_tickets.md) and two charts.

## What it does

1. **Data**: football-data.co.uk season CSVs (results, shots, shots on target, 1X2, over/under 2.5 and
   Asian handicap odds) that **you** download, or a **synthetic demo league** generated locally.
2. **Probabilities** for 1X2, double chance, over/under 1.5/2.5/3.5, BTTS and Asian handicap ±0.5/±1.5.
3. **Margin removal**: bookmaker odds are turned into fair probabilities (power method by default).
4. **Value**: edge = p_model − p_fair, EV = p × odds − 1. Only selections with EV above a threshold survive.
5. **Tickets**: singles and combos of 2 to 5 legs from different matches, each with its estimated win
   probability, **probability of losing**, total odds, EV, risk level, a one-sentence reason and a stake.
6. **Walk-forward backtest**: the model is refitted every week on the past only, then bets are simulated
   day by day with exactly the same rules as the live tool.

## Method and design decisions

| Step | Choice | Why |
|---|---|---|
| Goals model | **Dixon-Coles** (Poisson + low-score correction rho), exponential time decay (half-life 180 days), L2 shrinkage | Interpretable (attack/defence per team), gives a full score matrix, so **every market** (O/U, BTTS, handicap) comes from one coherent model |
| Ratings | **Elo** with home advantage and goal-difference multiplier; same-day results never leak | Simple, robust baseline; used as a feature and as an Elo-only model |
| ML | **Multinomial logistic regression** on form features + Dixon-Coles log-odds | Few thousand matches and noisy features: a linear model is as good as boosting and readable. XGBoost/LightGBM only once xG/line-ups are added |
| Calibration | Isotonic (or Platt) on the most recent 25 % of the training window | Probabilities must be *true* probabilities, since EV and Kelly depend on them |
| Model selection | Walk-forward: ML is used only if its **past out-of-sample** log loss beats Dixon-Coles | Prevents choosing a model with hindsight. In the demo, ML never wins, so Dixon-Coles is used |
| Features | goals for/against over 5 and 10 matches, shots on target over 5, recency-weighted form, rest days, Elo gap | All computed from matches **strictly before** the match date (tested) |
| Margin removal | **power** method (proportional available) | Bookmakers load more margin on long shots, and the power method accounts for it |
| Stakes | **¼ Kelly** on the current bankroll + hard caps | Kelly sizes by edge; the quarter fraction absorbs model error; caps bound the worst case |

### Risk management (`config.example.yaml`, applied before any ticket is shown)

| Rule | Default |
|---|---|
| Single | EV > 5 %, stake ≤ 2 % of bankroll |
| Combo | 2–5 legs, each leg EV > 2 %, total EV > 5 %, stake ≤ **min(10 €, 10 % of bankroll)** |
| Suspicious edge | edge > 10 points → excluded (far more often a model error than a gift) |
| Odds per leg | 1.20 to 4.00 |
| Same match in one combo | forbidden (correlation not modelled) |
| Daily stake / weekly loss | 20 € / 30 € (pause until next week) |
| Stop-loss | bankroll ≤ 50 € → the tool proposes nothing |
| Martingale, chasing losses | impossible: stakes are a fraction of the *current* bankroll, so they shrink after losses |

Combos are ranked by **expected log-growth** of the bankroll, not raw EV. Raw EV favours long, very
unlikely combos; log-growth penalises them, which is why most proposed combos have 2–3 legs.
Proposed combos share no leg.

## Results (synthetic demo league, so they say nothing about real markets)

The demo league has 20 fake teams over 5 seasons. The fake bookmaker knows the true team strengths up to a small
noise and adds a 6 % margin, which is a realistic setup: a real bookmaker knows more than a model built from results only.
Four seasons are predicted out of sample (1,470 matches).

**Probability quality (1X2, 870 matches where all models are available):**

| Model | Log loss | Brier |
|---|---|---|
| Dixon-Coles | 0.982 | 0.584 |
| Elo (logistic) | 0.984 | 0.585 |
| ML calibrated | 1.043 | 0.598 |
| **Bookmaker, margin removed** | **0.970** | **0.576** |
| Uniform 1/3 | 1.099 | 0.667 |

Calibration is good (predicted vs observed within a few points per bin, see chart), but the bookmaker is still more accurate.
The ML layer overfits on this amount of data, and the walk-forward selection correctly keeps Dixon-Coles.

**Betting, research run** (same rules, 1 € flat per ticket, no stop-loss, whole period):

| Tickets | n | ROI | 95 % CI | Hit rate | Hit rate promised by the model |
|---|---|---|---|---|---|
| Singles | 439 | **−10.2 %** | [−22.5 %, +2.0 %] | 33.0 % | 42.8 % |
| Combos | 409 | **−25.1 %** | [−42.6 %, −6.2 %] | 16.9 % | 26.3 % |

**Real run** (100 € bankroll, live rules): the stop-loss triggered after about 7 months, final bankroll 50.00 €, max drawdown 54 %.
Without a model, betting 1 € on every favourite returns −4.8 %. A 3-favourite combo returns −10.4 %.

### Honest interpretation

- **What works:** the pipeline is leak-free (tested), probabilities are calibrated, and the risk rules hold.
  The stop-loss capped the loss at exactly 50 €. The 10 € combo ceiling was never reached: the largest Kelly stake was 6.65 €.
- **What does not:** the model is **less accurate than the bookmaker**. Every "value" bet is therefore mostly a
  place where the model is *more wrong* than the market. Selecting bets by high EV concentrates exactly those errors.
  This is the **winner's curse**: displayed EV +16 % for singles, actual −10 %.
- **Why combos are worse:** the margin and the model error are paid on every leg and multiply. Combos lose
  significantly: the whole 95 % interval is below zero.
- **Why beating bookmakers durably is very hard:** closing odds aggregate the information of the whole market
  (injuries, line-ups, sharp money). Bookmakers keep a 5–15 % margin and limit winning accounts. A results-only model
  has strictly less information. The academic evidence is the same: closing lines are close to efficient, and
  public models rarely beat them after the margin is paid.
- **The right test before real money:** at least 150 tracked tickets with a positive **closing line value**
  (you got better odds than the closing price) *and* a 95 % ROI interval above 0. A backtest alone is never enough.

## Automatic daily run (`python -m footpicks auto`)

Every morning, without any action from you:

1. **Data**: downloads the football-data.co.uk results of the last 3 seasons (past seasons only once) and
   `fixtures.csv` (upcoming matches + odds) for Premier League, Ligue 1, Liga, Bundesliga and Serie A, at most every 12 h.
2. **Probabilities for every match and every market** in the next 3 days (1X2, double chance, O/U 1.5/2.5/3.5,
   BTTS, Asian handicap), from the same walk-forward model as the backtest.
3. **One proposal per match**: the best-EV priced selection. It is marked `VALUE` (EV above the threshold) or `INFO`
   (no value, do not bet). It is marked `NO ODDS` when the match has no odds: then only the probability is shown.
   Every day it also shows the **most likely combo** with its probability of losing and its EV, as information only.
4. **Tickets with a stake** only when there is value, within the risk limits. Otherwise: "no ticket today".
5. **Paper tracking**: every proposal is written to [`data/paper_ledger.csv`](data/paper_ledger.csv). It is settled
   with the real results and the **closing line value** (did we beat the closing odds?). Progress towards the
   150-ticket real-money decision is shown in every report.
6. **Report** in [`reports/daily/latest.md`](reports/daily/) (French) and, optionally, on **Telegram**.

GitHub Actions runs it at 07:17 UTC ([`.github/workflows/daily.yml`](.github/workflows/daily.yml)) and commits the
report and the paper ledger. Step-by-step setup (in French): [`docs/AUTOMATISATION.md`](docs/AUTOMATISATION.md).

## Use on real data (manual)

1. Season files from <https://www.football-data.co.uk/data.php> go in `data/raw/` (`auto` downloads them; or put
   them there yourself). Only the published CSV files are fetched, never HTML pages.
2. `python -m footpicks backtest` (optionally `--league E0`) writes `reports/backtest.md` and charts.
3. For upcoming matches, write two small CSVs (templates in [`examples/`](examples/)):
   - `fixtures.csv`: `date, league, home, away` (team names spelled as in football-data);
   - `odds.csv`: `date, league, home, away, market, selection, odds`, typed from your bookmaker.
     A market is only evaluated if **all** its selections are priced (needed to remove the margin).
4. `python -m footpicks today --fixtures examples/fixtures_example.csv --odds examples/odds_example.csv`
5. Record what you actually bet in `data/ledger.csv` (`date, kind, description, stake, odds, result` with
   result `won`/`lost`/`pending`). The bankroll, the weekly loss and the stop-loss are read from it.
   `python -m footpicks status` shows the limits.

### Data dictionary

| Column | Meaning | If missing |
|---|---|---|
| `date`, `league`, `season` | kick-off date, football-data code (E0, F1, SP1, D1, I1), season `2425` | row dropped / inferred |
| `home`, `away` | team names as written by the source | row dropped |
| `hg`, `ag` | full-time goals (NaN = upcoming) | upcoming match |
| `hs`, `as_`, `hst`, `ast` | shots, shots on target | NaN, shot features ignored by the imputer |
| odds `market`, `selection`, `odds`, `bookmaker` | decimal odds, Bet365 then Pinnacle then market average | market skipped |

**Not available for free here, and never invented:** xG, line-ups, injuries, weather, historical odds for
double chance, BTTS and O/U 1.5/3.5. The model computes those markets, but value can only be measured when *you*
provide the odds.

## Project structure

```
src/footpicks/
  data.py         football-data loader, synthetic demo league, data checks
  markets.py      market definitions, settlement, probabilities from a score matrix
  elo.py          leak-free Elo ratings
  dixon_coles.py  Dixon-Coles with time decay (analytic gradient)
  features.py     pre-match form features (strictly past data)
  ml.py           logistic regression + isotonic/Platt calibration
  pipeline.py     walk-forward predictions (used by backtest AND live tool)
  value.py        margin removal, edge, EV, Kelly, confidence
  tickets.py      value selections, singles, combos
  risk.py         risk manager (caps, limits, stop-loss)
  backtest.py     metrics, calibration, betting simulation, baselines
  report.py       Markdown output and charts
  sources.py      polite download of football-data CSV files (cached, rate-limited)
  daily.py        daily analysis: all matches x all markets, proposals, reports (FR)
  paper.py        paper ledger: record, settle, CLV, go/no-go progress
  notify.py       optional Telegram message
  cli.py          demo | backtest | today | status | auto
tests/            maths, risk rules, combos, loader, anti-leakage, end-to-end
notebooks/        walkthrough notebook
examples/         templates for fixtures and odds
```

## Limits

- Synthetic results only in this repository: real-data results depend on files you download.
- Combo probability assumes independence between different matches. That is reasonable, but not exact.
- Only half-goal Asian lines (no push handling for whole and quarter lines).
- football-data odds are taken shortly before kick-off, not at the time you would bet.
- The `today` command replays the whole history walk-forward: it is slow on many seasons, but consistent with the backtest.
- `fixtures.csv` only carries 1X2, O/U 2.5 and one Asian line: the other markets get probabilities, but no EV.
- football-data updates `fixtures.csv` a few times a week. A match added late may be missed by the morning run.

## Possible improvements

- **xG** (shots-based expected goals) instead of goals in the strength estimates: the largest known gain.
- **Line-ups and injuries** close to kick-off (paid APIs), and weather.
- **Bayesian hierarchical model** (PyMC) with partial pooling and full uncertainty on team strengths, so that
  stakes shrink when the model is unsure.
- **Closing line value** tracking: compare your odds to the closing odds, the best early indicator of skill.
- Correlated same-match combos via the joint score matrix (e.g. home win + over 2.5).
- Gradient boosting (LightGBM) once richer features exist. Other sports with Elo-style ratings (tennis, basketball).

## Disclaimer

This software is for education and research. It does not give financial or betting advice and guarantees nothing.
No pick is safe and no accumulator is guaranteed. Simulate first. Use real money only if you can afford to lose
all of it, only on licensed sites (ANJ in France), and never to win back losses.
