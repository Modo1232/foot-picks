# Backtest on the synthetic demo league

Matches predicted out-of-sample: 1470; matches where all models and the bookmaker are compared: 870.

## 1X2 probability quality (lower log loss / Brier = better)

| model                 |   log_loss |   brier |   accuracy |
|:----------------------|-----------:|--------:|-----------:|
| Dixon-Coles           |     0.9819 |  0.5838 |     0.5379 |
| Elo (logistic)        |     0.9835 |  0.5851 |     0.5437 |
| ML calibrated         |     1.0433 |  0.5975 |     0.5230 |
| Final model           |     0.9819 |  0.5838 |     0.5379 |
| Bookmaker (no margin) |     0.9700 |  0.5759 |     0.5414 |
| Uniform 1/3           |     1.0986 |  0.6667 |   nan      |

## Calibration of the final model (pooled H/D/A)

|         |   predicted |   observed |       n |
|:--------|------------:|-----------:|--------:|
| 0.0-0.1 |       0.077 |      0.070 |  71.000 |
| 0.1-0.2 |       0.164 |      0.182 | 522.000 |
| 0.2-0.3 |       0.240 |      0.241 | 884.000 |
| 0.3-0.4 |       0.352 |      0.345 | 336.000 |
| 0.4-0.5 |       0.451 |      0.434 | 288.000 |
| 0.5-0.6 |       0.547 |      0.576 | 236.000 |
| 0.6-0.7 |       0.645 |      0.597 | 159.000 |
| 0.7-0.8 |       0.741 |      0.723 |  94.000 |
| 0.8-0.9 |       0.843 |      0.850 |  20.000 |

## Simulated betting (same rules as the live tool)

| type   |   tickets |   staked |   profit |    roi |   roi_ci95_low |   roi_ci95_high |   hit_rate |   expected_hit_rate |   mean_displayed_ev |
|:-------|----------:|---------:|---------:|-------:|---------------:|----------------:|-----------:|--------------------:|--------------------:|
| single |        92 |  126.210 |   -5.660 | -0.045 |         -0.331 |           0.247 |      0.348 |               0.418 |               0.163 |
| combo  |        85 |  107.990 |  -44.337 | -0.411 |         -0.735 |          -0.038 |      0.118 |               0.241 |               0.281 |

Final bankroll: **50.00 EUR** (start 100.00). Max drawdown: **54.1%**.

## Research run: same rules, no stop-loss, 1 EUR flat per ticket, whole period

The real run above can stop early (stop-loss). This run measures the selection rules themselves over every match. `expected_hit_rate` is what the model promised; `hit_rate` is what happened. The gap is model overconfidence (winner's curse).

| type   |   tickets |   staked |   profit |    roi |   roi_ci95_low |   roi_ci95_high |   hit_rate |   expected_hit_rate |   mean_displayed_ev |
|:-------|----------:|---------:|---------:|-------:|---------------:|----------------:|-----------:|--------------------:|--------------------:|
| single |       439 |  439.000 |  -44.660 | -0.102 |         -0.225 |           0.020 |      0.330 |               0.428 |               0.157 |
| combo  |       409 |  409.000 | -102.855 | -0.251 |         -0.426 |          -0.062 |      0.169 |               0.263 |               0.271 |

## Naive baselines (no model): the cost of the bookmaker margin

| strategy                          |   bets |    roi |   hit_rate |
|:----------------------------------|-------:|-------:|-----------:|
| favourite flat 1 EUR              |   1470 | -0.048 |      0.539 |
| 3 shortest favourites combo 1 EUR |    147 | -0.104 |      0.313 |

> WARNING: betting involves a real risk of losing money. No pick is safe, no accumulator is guaranteed. Bookmaker margins make the average bettor lose. Only stake money you can afford to lose entirely. 18+ only. France: Joueurs Info Service 09 74 75 13 13.
