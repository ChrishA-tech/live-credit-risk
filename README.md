# Live credit risk | US credit-card delinquency

Forecast the next quarter’s seasonally adjusted credit-card delinquency rate at US commercial banks. The runner fetches the latest available [Federal Reserve series via FRED](https://fred.stlouisfed.org/series/DRCCLACBS) on each default run. This source publishes quarterly, so the dataset changes with releases and revisions.

## Run

Use Python 3.11 or 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

The run writes `results/metrics.json` and saves the exact FRED CSV and its SHA-256 for reproducibility. To replay the bundled observations offline, run `python run.py --snapshot results/fred_snapshot.csv`. Keep a separate copy of the snapshot if you want to compare future revisions.

## Validation design

- Compare a no-change forecast and a ridge autoregression against a TensorFlow network that predicts the change from the current rate. All forecasts use the four most recent quarterly rates.
- Fit models and scaling before the 24-quarter chronological holdout. Forecast one quarter at a time using already observed lags and frozen weights. After evaluation, refit using all observations to generate the next-quarter forecasts.
- Measure mean absolute error in percentage points. Estimate uncertainty for TensorFlow versus no change using 2,000 paired circular bootstrap resamples with four-quarter blocks. Advance the challenger only when its upper interval bound is below zero and its MAE is lower than ridge’s.
- Perturb the latest observed rate by +0.5 percentage points, keeping the other three lags fixed, and measure the change in each refitted model’s forecast. This measures model sensitivity rather than a causal effect.

## Model risks and governance

The target is an aggregate US portfolio rate. The project supports research into delinquency trends at that level. Current FRED observations may contain revisions that would have been unavailable at historical forecast origins. Treat the backtest as a retrospective evaluation on the latest vintage. A point-in-time evaluation would use historical vintages and release timestamps. The short holdout limits the reliability of the bootstrap interval, and changes in underwriting, portfolio mix or economic conditions can weaken the value of historical lags.

For a PRA SS1/23-style review, register the forecast’s purpose and use limits, assign a model owner and reviewer, retain source snapshots and dated forecasts, have a reviewer reproduce and challenge the benchmark comparison, and track forecast error after each release. Require stronger evidence across vintages and economic regimes before advancing a challenger for decision use. [PRA SS1/23](https://www.bankofengland.co.uk/prudential-regulation/publication/2023/may/model-risk-management-principles-for-banks-ss)

## Verified live run

The feed supplied 143 quarters from 1991 Q1 through 2026 Q3, when the observed rate was 2.83%. The holdout ran from 2020 Q4 through 2026 Q3.

| Forecast | Holdout MAE (pp) | 2026 Q4 forecast |
|---|---:|---:|
| No change | 0.116 | 2.830% |
| Ridge autoregression | 0.078 | 2.836% |
| TensorFlow | 0.100 | 2.816% |

The TensorFlow-minus-no-change MAE difference was −0.015 pp (95% paired block bootstrap interval −0.056 to +0.020 pp). Ridge had the lowest observed error and is the candidate for further validation. TensorFlow did not meet the advancement rule. The +0.5 pp latest-observation scenario moved the TensorFlow forecast by +0.650 pp.
