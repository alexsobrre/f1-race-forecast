# Formula 1 Podium Forecast: Can Data Improve on Recent Form?

## Abstract

This project tests whether historical driver and team performance can improve predictions of who will finish on an F1 podium. In the 2025 backtest, the selected model averaged 1.96 correct podium picks out of three, compared with 1.71 for recent driver form, although its advantage was smaller in 2026. The recommendation is to publish forecasts before each race and evaluate them over time before treating the improvement as dependable.

The last race gives fans an instinct about who looks strong. This project tests whether historical performance can turn that instinct into better **next-race podium probabilities**, using FastF1 and a chronological backtest.

**Finding:** in the primary 2025 evaluation, Random forest averaged **1.96 correct podium picks out of three**, versus **1.71** for a recent-driver-form rule. Its Brier probability error was **0.075**, versus **0.083**—approximately **10.5% lower**. Paired race-bootstrap intervals supported lower probability error against both form baselines in this sample. This is evidence from a retrospective backtest, not a guarantee of future performance.

**December 1 update:** Qatar is the latest result; section 11 scores the saved Las Vegas forecast and distinguishes Qatar’s retrospective evaluation. The new forecast is Abu Dhabi on December 6.

## 1. Define a forecast that can be tested

The question is: **Can historical driver and team performance improve next-race podium forecasts beyond simple rules, and how reliable are those forecasts?**

The first edition forecasts before the race weekend. Each driver receives a podium probability, and the top three form a shortlist. Ranking by podium likelihood is **not an exact finishing-order prediction**. The scope deliberately excludes current-weekend qualifying and practice, which would belong to a separate post-qualifying edition.

## 2. Collect and inspect historical races

FastF1's Ergast interface retrieves race results from Jolpica-F1. This snapshot contains **3,942 driver-race rows across 195 races**, from 2018 through completed 2026 events. Sprint outcomes are excluded. The target is official classified position 1–3, including the source's treatment of non-finishers.

Pagination is handled explicitly, duplicate driver-race keys are checked, and every race must contain three podium finishers. Raw season snapshots and a provenance manifest support reproducibility. The most recent downloaded race is **Qatar Grand Prix on 2026-11-29**; the next scheduled race is **Abu Dhabi Grand Prix on 2026-12-06**. The cutoff is **2026-12-01**.

**Why this helps:** a forecast built on an incomplete or stale race table is unreliable before modeling begins. The pipeline refuses to produce a forecast if results for the latest scheduled completed race are missing.

## 3. Turn past performance into pre-race evidence

Features summarize prior five-start driver finish, grid position, podium frequency, and completion; prior ten driver-start team form; current-season podium frequency; and previous circuit results. Finish/grid metrics are normalized by field size. Available history and experience expose how much evidence exists for each driver.

Grid history measures past starting positions, including penalties—not upcoming qualifying. Unknown history receives neutral defaults and smoothed podium rates rather than zero-risk assumptions. Driver/team states update only after **every** driver in a race receives pre-race features. Tests verify that changing a race's outcomes leaves that race's features unchanged, while correctly changing later features.

**Why this helps:** the model learns from information that could exist at forecast time. It cannot improve its apparent accuracy by using the result it is meant to predict.

## 4. Explore patterns before choosing models

Training-era EDA uses 2019–2023, with 2018 warming up rolling histories. The notebook compares earlier podium-form groups with next-race outcomes and examines team podium concentration. Counts accompany rates so sparse groups are visible.

![Training-era evidence](figures/training_eda.png)

**Interpretation:** historical form and team strength contain useful information, but an association does not establish causality. Their predictive value also makes them demanding baselines: a complex model should improve on these simple signals.

## 5. Compare methods under chronological evaluation

- **Field prevalence:** 3 divided by the entrant count; no driver-specific information.
- **Recent podium form:** a smoothed prior-five-start podium rate.
- **Team podium form:** a smoothed prior-ten-driver-start team podium rate.
- **Logistic regression:** an additive model of podium log-odds using standardized features.
- **Random forest:** 120 constrained trees capturing nonlinear relationships and interactions, maximum depth 6 and minimum leaf size 15.

Before each backtested race, models train only on earlier races. Race participants remain together; preprocessing is fitted to training data. Models have fixed settings and no extensive tuning search. **2024 selects the learned method using mean race-level Brier score; 2025 is the primary later evaluation; 2026 is reported separately.** Models refit as earlier races become available, mirroring rolling use.

The 2024 Brier scores were 0.09079 for random forest and 0.09081 for logistic regression. That tiny development difference selects random forest by the stated rule; it does not establish a meaningful advantage over logistic regression.

## 6. Answer the forecasting question

| Method | 2025 Brier error ↓ | Correct podium picks out of 3 ↑ | Exact podium set |
|---|---:|---:|---:|
| Field prevalence | 0.128 | 0.21 | 0.0% |
| Recent podium form | 0.083 | 1.71 | 16.7% |
| Team podium form | 0.090 | 1.62 | 4.2% |
| Logistic regression | 0.075 | 1.88 | 16.7% |
| Random forest | 0.075 | 1.96 | 12.5% |

![Primary evaluation comparison](figures/holdout_comparison.png)

Brier score measures squared probability error; lower is better. Correct podium picks measures the average number of actual podium drivers in a three-driver shortlist. Exact podium set requires all three, irrespective of order. Field-prevalence ties are broken alphabetically, so its shortlist score is not a random-selection benchmark. Randomly selecting three of N entrants has expected 9/N podium hits.

**Interpretation:** the selected model improves both probability error and average podium capture over the driver/team form baselines in 2025. However, it identifies the complete podium set in only **12.5% of races**. More correct individual picks does not mean reliably predicting all three. Logistic regression is very close in probability error and has a higher exact-set rate in this sample, so the project does not establish that random forest dominates every metric.

The 2025 model-minus-recent-form Brier difference is approximately **−0.0087**, with a paired race-bootstrap 95% interval of **−0.0137 to −0.0036**. Against team form, the difference is **−0.0157**, with an interval of **−0.0221 to −0.0099**. Resampling whole races preserves within-race dependence. These intervals support the sample comparison but omit uncertainty from all analytical choices and future changes.

## 7. Check reliability, explanations, and failures

![Probability calibration](figures/calibration.png)

Calibration compares predicted probabilities with observed podium frequencies in bins. The diagonal represents agreement; above it indicates underestimated podium frequency and below it overestimation. The plot should be read with Brier and log loss, rather than used to certify individual probabilities. This version does not fit a separate calibration model.

A frozen-fit permutation diagnostic trains through 2024 and evaluates 2025. Current-season podium frequency and previous starting-grid performance have the largest individual effects in that diagnostic. Correlated features share information; this is predictive contribution, not causal explanation. The notebook also displays races with the fewest correct picks, with actual podiums beside forecasts.

In **22 completed 2026 races**, random forest averages **1.55 correct picks** and Brier **0.083**, versus **1.50** and **0.088** for recent form. Exact-set rate: **0.0%**. These are rolling retrospective evaluations.

**Interpretation:** historical success does not make the model dependable in every season. Changes in cars, teams, and drivers can weaken older relationships. The 2026 results are a diagnostic, not a reason to choose a different model after seeing the holdout.

## 8. Forecast the next race with a declared cutoff

**Abu Dhabi Grand Prix — December 6, 2026. Information cutoff: December 1, 2026.** The model is refitted using completed races through Qatar on November 29. This snapshot contains **3,942 driver-race observations across 195 races**, including 2018 warm-up history. The random forest settings and the original 2024 model-selection rule remain unchanged.

| Podium-likelihood rank | Driver | Podium probability |
|---|---|---:|
| 1 | Max Verstappen | 65.8% |
| 2 | Andrea Kimi Antonelli | 57.1% |
| 3 | George Russell | 44.6% |
| 4 | Charles Leclerc | 40.6% |
| 5 | Lando Norris | 36.3% |

![Next-race forecast](figures/next_race_forecast.png)

These are independent marginal podium probabilities, not exact finishing-order predictions, and need not sum to three. The roster carries forward Qatar entrants provisionally; no upcoming practice, qualifying, sprint or weather information is used. [Saved December 1 forecast](forecasts/2026-12-01_preweekend_podium_forecast.csv). [Official calendar](https://www.formula1.com/en/racing/2026).

## 9. Score saved forecasts and label retrospective reconstructions

Mexico on November 1 was the race immediately after COTA, not a separate additional race. The original [October 12 COTA forecast](forecasts/2026-10-12_preweekend_podium_forecast.csv) remains byte-for-byte unchanged. Its saved date provides a pre-race artifact. No corresponding pre-race Mexico forecast existed locally. The Mexico edition below was **created November 2 as a retrospective reconstruction**, using results through COTA on October 25 only. It must not be presented as a prediction actually issued before Mexico.

| Race / edition | Predicted podium shortlist (unordered) | Actual podium in finishing order | Correct picks / 3 | Brier error ↓ |
|---|---|---|---:|---:|
| United States Grand Prix — saved pre-race | Andrea Kimi Antonelli; Max Verstappen; George Russell | Andrea Kimi Antonelli; Charles Leclerc; Max Verstappen | 2 | 0.0604 |
| Mexico City Grand Prix — retrospective | Andrea Kimi Antonelli; Max Verstappen; Charles Leclerc | Max Verstappen; Lewis Hamilton; Andrea Kimi Antonelli | 2 | 0.0532 |

Brier error is the average squared difference between a podium probability and the 0/1 outcome: lower is better. Correct-pick counts measure the three-driver shortlist, not finishing order. A single race is too little evidence for a model-accuracy claim.

**United States Grand Prix:** random-forest Brier 0.0604; recent-driver-form 0.0504; team-form 0.0784. 

**Mexico City Grand Prix:** random-forest Brier 0.0532; recent-driver-form 0.0504; team-form 0.0746. The carried-forward roster differs from the actual field: unforecast entrants **ryo_hirakawa**; forecast nonstarters **ocon**. All three Brier comparisons use the same 22 forecast drivers; nonstarters receive a no-podium outcome, while entrants with no forecast retain missing probabilities and are explicitly excluded. This is not a full-actual-field Brier score. The mismatch is a practical limitation of using the previous race roster, not a reason to silently replace a driver after seeing the outcome. 

Across **19 completed 2026 races**, the rolling historical evaluation averages **1.63 correct picks out of three**, Brier **0.0813**, and **0.0%** exact podium sets. Recent-driver-form averages **1.58** picks with Brier **0.0841**. These rolling historical evaluations use each race's known participant rows and are distinct from scoring the provisional-roster saved forecast. No model settings were changed in response to these results.

**Interpretation:** The recent-driver-form rule has lower Brier error than the random forest on both of these races, despite the forest’s modest advantage across the broader 2026 backtest. COTA provides a genuine check of an existing artifact; Mexico is an information-restricted backtest. The entrant mismatch makes roster verification a concrete next improvement. Continue preserving forecasts before each race and compare probability error and shortlist capture against the simple rules over many races.

Audit trail: [race summary](reports/recent_race_evaluation.csv), [COTA driver scoring](reports/cota_2026_driver_evaluation.csv), [Mexico driver scoring](reports/mexico_2026_reconstructed_driver_evaluation.csv), [reconstructed Mexico forecast](forecasts/2026-11-02_reconstructed_2026-11-01_mexico.csv), and [cutoff and integrity audit](reports/forecast_audit_2026-11-02.json). Official results: [COTA](https://www.formula1.com/en/results/2026/races/1297/united-states/race-result), [Mexico](https://www.formula1.com/en/results/2026/races/1298/mexico/race-result). Schedule: [Formula 1](https://www.formula1.com/en/racing/2026).

## 10. November 10: compare the saved Brazil prediction with the outcome

The **November 2 pre-race forecast** shortlisted **Max Verstappen; Andrea Kimi Antonelli; Lewis Hamilton**. The actual podium was **Lando Norris; Max Verstappen; Isack Hadjar**, in finishing order. The shortlist captured **1 of 3** podium finishers. [Official Brazil classification](https://www.formula1.com/en/results/2026/races/1299/brazil/race-result).

| Probability method | Brazil Brier error (lower is better) |
|---|---:|
| Saved random forest | 0.0916 |
| Saved recent-driver-form rule | 0.1045 |
| Saved team-form rule | 0.0935 |

Brier error measures the mean squared distance between the forecast probability and the 0/1 podium outcome. All methods use the saved November 2 probabilities, not probabilities refitted after Brazil. The comparison covers **22 forecast drivers**. Unforecast actual entrants: **rafael_camara**. Forecast nonstarters: **ryo_hirakawa**. Where rosters differ, nonstarters count as no podium and new entrants retain missing probabilities; the exported audit exposes this rather than silently filling predictions.

**Interpretation:** the random forest had lower probability error than the recent-driver-form rule on this race. This was a miss for the three-driver shortlist. We should evaluate both shortlist hits and probability error rather than label every non-podium favorite a certainty that failed. One race does not establish general model reliability; the model settings remain unchanged. The original Brazil artifact is checked against its SHA-256 hash before scoring and remains untouched.

Across **20 completed 2026 races**, the rolling retrospective random forest averages **1.60 correct picks out of 3**, with Brier **0.0817**, versus **1.55** and **0.0852** for recent-driver form. These historical race-field evaluations are separate from the saved provisional-roster forecast evaluations. Mexico remains labeled retrospective; COTA and Brazil have preserved pre-race artifacts.

Audit: [Brazil summary](reports/brazil_2026_evaluation.csv), [driver-level comparison](reports/brazil_2026_driver_evaluation.csv), [integrity audit](reports/forecast_audit_2026-11-10.json), and [all recent scored editions](reports/recent_race_evaluation.csv).

## 11. December 1: Las Vegas forecast scoring and the latest Qatar outcome

FastF1/Jolpica now includes Las Vegas and Qatar. The latest classified Qatar podium is **Andrea Kimi Antonelli; George Russell; Oscar Piastri**, in finishing order. [Official Qatar result](https://www.formula1.com/en/results/2026/races/1301/qatar/race-result).

### Score the preserved Las Vegas forecast

The November 10 forecast shortlisted **Max Verstappen; Andrea Kimi Antonelli; Charles Leclerc**. The actual podium was **Max Verstappen; Lando Norris; Oscar Piastri**, in finishing order. It captured **1 of 3** podium finishers. The forecast file remains unchanged; probabilities were not recomputed to score it. Las Vegas ran November 21 locally and November 22 in UTC, as recorded by the API. [Official Las Vegas result](https://www.formula1.com/en/results/2026/races/1300/las-vegas/race-result).

| Saved probability method | Las Vegas Brier error ↓ |
|---|---:|
| Random forest | 0.0926 |
| Recent driver form | 0.1045 |
| Team form | 0.1188 |

Brier error is the average squared difference between a probability and the 0/1 podium outcome. Lower is better. All three methods use the same **22 forecast-driver roster**. Unforecast actual entrants: **none**. Forecast nonstarters: **none**. When rosters differ, nonstarters receive a no-podium outcome; new entrants retain missing probabilities and are explicitly excluded from the forecast-roster Brier score.

**Interpretation:** a shortlist hit and a probability score answer different questions. This result provides another check of a real saved pre-race artifact, but a small number of races cannot establish stable predictive superiority. Comparing with simple form rules remains essential; settings were not tuned after observing these outcomes.

### Qatar has no saved pre-race forecast

No pre-race Qatar forecast existed in the project. Its rolling historical evaluation is therefore labeled **retrospective**, not a live forecast success. It trains only on earlier race dates and uses the actual historical field as the participant proxy, with current revised source data. The random-forest shortlist was **Max Verstappen; Andrea Kimi Antonelli; Charles Leclerc**, capturing **1 of 3** with Brier **0.1006**.

| Qatar retrospective method | Correct picks / 3 | Brier error ↓ |
|---|---:|---:|
| Field prevalence | 1 | 0.1178 |
| Logistic regression | 1 | 0.0869 |
| Random forest | 1 | 0.1006 |
| Recent podium form | 1 | 0.1248 |
| Team podium form | 1 | 0.1074 |

**Current-season context:** across **22 completed 2026 races**, rolling random forest averages **1.55** correct picks with Brier **0.0830**; recent-driver form averages **1.50** with Brier **0.0879**. These retrospective race-field scores are distinct from scoring saved provisional-roster forecasts.

**Practical outcome:** the next clean prospective test is the preserved December 1 Abu Dhabi edition. Keep the forecast unchanged, score it after the official result, and continue reporting misses and baseline comparisons. This is an analytical forecast, with no claim of guaranteed outcomes or financial returns.

Audit: [Las Vegas summary](reports/las_vegas_2026_evaluation.csv), [Las Vegas driver scoring](reports/las_vegas_2026_driver_evaluation.csv), [Qatar retrospective summary](reports/qatar_2026_retrospective_evaluation.csv), and [December integrity audit](reports/forecast_audit_2026-12-01.json).

## Conclusion: outcome and theoretical impact

**Historical performance improved podium forecasts beyond simple form rules in the primary evaluation**, under this protocol. The result is strongest for probability error and average podium capture, and weaker for complete-podium prediction. Current-season performance also shows a smaller advantage. The retrospective design and limited number of races make prospective tracking essential.

The theoretical value is a repeatable tool for fans and analysts to compare contenders, communicate uncertainty, and measure forecast quality instead of relying solely on the latest result. It could support richer race previews and explainable performance analysis. This project does not establish financial returns or guaranteed outcomes.

COTA, Brazil, and Las Vegas now supply scored pre-race artifacts. The next prospective test is the saved Abu Dhabi edition: score it after the event without changing its original predictions. Repeating that process across races would show whether the backtest advantage survives real use. Future extensions include verified entry lists, a separate post-qualifying model, recency/regulation sensitivity, calibrated probabilities validated chronologically, and a jointly coherent ranking model.

## Reproduce

Use **Python 3.12** and the included dependency pins. The Desktop project already has a `.venv` and VS Code environment settings. Select that environment and run [f1_race_forecast.ipynb](f1_race_forecast.ipynb) from top to bottom with the project folder as the working directory. Existing season snapshots permit reruns without repeating API downloads; initial retrieval requires network access.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Changing the cutoff and refreshing data creates a new forecasting run. Archive existing forecast files first and do not overwrite a published forecast to incorporate its outcome. Full environment versions are recorded in [environment_versions.txt](environment_versions.txt).

## Project files

- [Notebook](f1_race_forecast.ipynb): narrative, analysis, actual outputs, and interpretation.
- [Forecasting code](src/forecast.py): retrieval, lagged features, walk-forward models, and evaluation.
- [Backtest metrics](reports/backtest_metrics.csv) and [driver-level predictions](reports/backtest_predictions.csv): audit trail.
- [Paired race bootstrap](reports/paired_race_bootstrap.csv), [feature importance](reports/feature_importance.csv), and [race errors](reports/2025_race_errors.csv): reliability and explanations.
- [Conclusion](reports/conclusion.md) and [data manifest](data/manifest.json): findings and provenance.
- [Leakage tests](tests/test_information_boundary.py): meaningful information-boundary checks.

## Sources and limits

[FastF1](https://github.com/theOehrly/Fast-F1) accesses data through [Jolpica-F1](https://github.com/jolpica/jolpica-f1). [Official Formula 1 calendar](https://www.formula1.com/en/racing/2026). Software licensing and source-data rights are distinct; consult provider terms before redistributing source datasets.

Limitations include a small number of independent races, retrospectively designed evaluation, historical entrant/field-size proxies, provisional future entrants, structural changes across seasons, and missing current-weekend conditions. Telemetry and current qualifying are intentionally outside this first forecast. The repository presents analysis and forecasts, not a deployed prediction service.
