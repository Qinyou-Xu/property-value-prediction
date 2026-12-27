# Assessed Property Value Prediction

Gradient-boosting ensemble for predicting assessed property values from building, land and location data. Built for the STAT 3106 (Fall 2026) course Kaggle-style competition.

**Result:** 7th of 21 on the final leaderboard. The final submission reached a Kaggle private RMSE of **$97,783** and a full-test RMSE of **$100,954**.

> TODO before publishing: confirm that the rank above is the private-leaderboard rank, and check your course policy on publishing competition code.

---

## Problem

- Training set: 400,000 properties. Test set: 193,638 properties.
- Metric: RMSE in dollars. A few very large errors move the score a lot, because the target has a long upper tail (median about $313K, 99.9th percentile about $7.9M).

## Approach

| Step | What I did |
|---|---|
| Target design | Predicted value per square foot, then multiplied by building area to get dollars. Used area-based sample weights so the fit matches dollar RMSE. |
| Neighborhood information | Nested out-of-fold target encoding with shrinkage toward broader groups, so a row's own label never leaks into its features. |
| Land-area fix | Found that about 2% of `AREA_SIZE` values were recorded in acres, not square feet. Converted values below 100 (x 43,560). |
| Models | 17 LightGBM / XGBoost models (14 ratio-target, 3 raw-target). |
| Ensemble | Equal average of the ratio models that pass a CV cutoff, plus a 10% raw-target blend as a hedge. |
| Validation | 10% holdout plus 5-fold CV on the rest, with combined out-of-sample RMSE. Differences under about $3K were treated as noise. |

## Key findings

- **The land-area unit fix was the clearest single gain.** It improved all 17 models, lowering cross-validation RMSE by about $4.5K to $19.3K. I found it by inspecting the largest out-of-sample errors.
- **Predicting value per square foot helped a lot.** In one comparison after the land fix, combined RMSE was about $153.6K for the raw target and $108.4K for the ratio target. Other training settings also differed between those two runs.
- **Errors are concentrated.** The 25 largest test errors account for 50.7% of squared error.
- **Subgroup bias was small and checked with intervals.** I compared actual-to-predicted ratios by group with 95% intervals, and called a group material only if the interval excluded 1 and the ratio differed from 1 by more than 1%.
- **Public and private leaderboards disagreed on several choices.** I compared submissions on the full test set after the competition rather than trusting either board alone.

The full write-up, with figures and caveats, is in `report/after_action_report_v5.pdf`.

## Repository layout

```
.
├── README.md
├── report/                      # after-action report (PDF)
├── notebooks/
│   ├── stat3106_comp_01_start.ipynb ... stat3106_comp_08_refit_full.ipynb   # experiment history
│   ├── stat3106_comp_final_pipeline.ipynb      # single clean pipeline for the final submissions
│   ├── stat3106_comp_figures_tables_v3.ipynb   # figures 1-9 and score tables
│   ├── stat3106_comp_09_report_analysis.ipynb  # subgroup bias, feature importance
│   └── stat3106_comp_10_public_private_scores.ipynb
├── figures/
├── tables/
└── experiment_log.csv           # 47 logged experiments
```

## How to reproduce

1. Open `notebooks/stat3106_comp_final_pipeline.ipynb` in Google Colab (a CPU runtime is enough).
2. Run all cells. The notebook downloads the course data, trains the models (or reuses cached results) and builds the ensemble.
3. The last cell compares the rebuilt submissions with the originally submitted files and prints PASS or FAIL.

Settings are environment variables: `STAT3106_OUT` (output folder), `STAT3106_QUICK=1` (60k-row smoke test, never submit), `STAT3106_FORCE=1` (retrain everything; several hours).

**Reproducibility checks I ran:** rebuilding the ensemble from cached models matched the submitted files to within floating-point rounding (max difference about 1e-8 dollars). A full retrain of one model matched exactly in one run and differed slightly in another because of early stopping.

## Data

The competition data comes from the course and is **not included** in this repository. The notebooks download it from the course site. The instructor's unblinded test labels were used only for aggregate evaluation after the competition, never for training or model selection.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Google Colab.

## AI assistance

I used Claude (Anthropic) to help write the competition pipeline, the analysis notebooks, the plotting and diagnostic code, and this README. I used it to check numbers in my slides and report draft. I wrote the report text myself. Each experiment's AI help is recorded in the `ai_help` column of `experiment_log.csv`. I used ChatGPT to check the saved predictions.

## Notes

Some code comments and log entries are in Chinese because that is the language I take notes in. They do not affect how the code runs.
