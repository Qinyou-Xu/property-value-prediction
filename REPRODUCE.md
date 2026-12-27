# STAT 3106 Fall 2026: Property Value Competition, Code and Reproduction Guide

This folder contains the code, logs and outputs behind my final report. All data are the instructor-provided
files (training, test features, additional improvements file). No external data were used.
The data files themselves are **not** included in this folder; the notebooks download them from the course URL.

## 1. Quick start (reproduce the final submissions)

1. Open **`stat3106_comp_final_pipeline.ipynb`** in Google Colab (CPU runtime is enough).
2. Run all cells (Runtime → Run all). On Colab it mounts Google Drive and writes everything to
   `MyDrive/stat3106_competition/`. To use another folder, set the environment variable `STAT3106_OUT`.
3. The notebook retrains the models (or reuses cached results in the output folder, see section 4),
   builds the ensemble and writes:
   * `sub_final_cut7_raw10.csv` (the 7-model ensemble plus 10% raw-target blend; **submitted as `sub_v9_cut7_raw10`**)
   * `sub_final_cut10_raw10.csv` (the 10-model version; **submitted as `sub_v9_cut10_raw10`**)
4. The last cell compares these files with the submitted `sub_v9_*` files and prints PASS/FAIL.

Settings (all inside the notebook / environment variables, nothing else needs editing):

| Setting | Value / variable |
|---|---|
| Random seed | 3106 |
| Data location | `STAT3106_DATA` (default: the course URL) |
| Output folder | `STAT3106_OUT` |
| Smoke test (60k rows, **never submit**) | `STAT3106_QUICK=1` |
| Ignore cached models and retrain everything | `STAT3106_FORCE=1` |

Library versions used are printed at the top of the notebook output (Python, numpy, pandas, LightGBM, XGBoost, scikit-learn).

## 2. What reproduction gives (my own checks)

* **Ensemble assembly from cached models:** reproduces my submitted files with maximum absolute difference
  7.45e-09 (cut7) and 1.49e-08 (cut10), which is floating-point rounding.
* **Retraining a single model from scratch** (`ratio_w2_te`), run twice in two separate Colab sessions:
  * Latest run (CPU/GPU settings as printed at the top of the notebook): identical best iterations on all 5 folds
    ([1824 1274 775 1932 2996]), OOF RMSE 108,020, holdout RMSE 89,413, test predictions identical (max difference 9e-10).
  * An earlier run: four of five folds identical; on one fold LightGBM early stopping chose 2,969 instead of 1,932 trees.
    OOF RMSE 108,009 vs 108,020, holdout 89,413 in both; RMSE of the test-prediction difference 1,239
    (median relative difference 0.10%, correlation 0.999998).
  So a full retrain can match exactly or differ slightly through early stopping (multithreading / library or hardware
  differences); the differences are small compared with the roughly $3K seed noise of a whole ensemble.
  Bit-for-bit equality can also change with library versions or CPU vs GPU XGBoost.

## 3. Method summary (details are in the report)

* Target: the ratio Y / effective building square feet, with sample weights (SF/mean)^p so that the fit matches dollar RMSE.
* Neighbourhood information: nested out-of-fold target encoding (no leakage from a row's own label).
* Land-area fix: `AREA_SIZE` values below 100 are treated as acres and multiplied by 43,560 (1.98% of training rows).
* Ensemble: 17 models (14 ratio-target, 3 raw-target); the final blend keeps the ratio models whose single-model CV RMSE is at most
  $112.5K (cut7) or $116.5K (cut10) and mixes in 10% raw-target predictions as a hedge.
* Validation: 10% holdout (seed 3106) + 5-fold CV, combined RMSE; differences under about $3K are treated as noise.

## 4. Files and what each one does

Run order for the full history; **only the final pipeline is needed to reproduce the submissions.**

| File | Purpose |
|---|---|
| `stat3106_comp_01_start.ipynb` | first baselines (mean, linear on square feet, raw LightGBM) |
| `stat3106_comp_02_model.ipynb` | first tuned gradient-boosting models |
| `stat3106_comp_03_ratio_te.ipynb` | ratio target and target encoding |
| `stat3106_comp_04_cap_stack.ipynb` | capping / stacking experiments |
| `stat3106_comp_05_diverse_ens.ipynb` | more diverse ensemble members |
| `stat3106_comp_06_te2_hedge.ipynb` | second-level encodings and the raw-target hedge |
| `stat3106_comp_07_lot_units.ipynb` | diagnosis and fix of the lot-area unit problem |
| `stat3106_comp_08_refit_full.ipynb` | refit on full data (basis of the `sub_v10` mix) |
| **`stat3106_comp_final_pipeline.ipynb`** | **single clean pipeline that reproduces the final submissions** |
| `stat3106_comp_figures_tables_v3.ipynb` | figures 1–9 and score tables used in the report (reads cached predictions, no training) |
| `stat3106_comp_09_report_analysis.ipynb` | subgroup bias, feature importance, experiment-log summary, test-set evaluation (needs the final pipeline's cache; one small LightGBM refit for importance) |
| `stat3106_comp_10_public_private_scores.ipynb` | public vs private score of every submission, full-test RMSE (about 1 minute) |
| `experiment_log.csv` | log of all experiments (id, date, model, features, validation, validation RMSE, public score, submission file, AI-help column, notes) |
| `sub_*.csv` | all submitted prediction files, same names as on Kaggle |
| `figures/`, `tables/` | generated figures and CSV tables |

Cache files in the output folder make reruns fast: `cache_<model>.npz` hold the saved predictions of each model, and `cache_train*.parquet`, `cache_test*.parquet`, `cache_impr*.parquet` hold the downloaded course data.
Delete the `.npz` files or set `STAT3106_FORCE=1` to retrain all models from scratch (several hours).

### Order for the report outputs
1. `stat3106_comp_final_pipeline.ipynb` (creates the cache and the final files).
2. `stat3106_comp_figures_tables_v3.ipynb` → `fig1`–`fig9`, `table_final_scores.csv`.
3. `stat3106_comp_09_report_analysis.ipynb` → `fig10`–`fig14` and subgroup / importance tables.
4. `stat3106_comp_10_public_private_scores.ipynb` → `fig15`, `table_all_submissions_scores.csv`, `table_decision_pairs.csv`.

Notebooks 09 section 6 and notebook 10 use the instructor's unblinded file `data_all_unblinded.csv`
(put it in the output folder or set `STAT3106_UNBLINDED`). It is used only for aggregate evaluation
after the competition; it was not used for any model or submission. Account numbers in it are never used.

## 5. Figure and table index

| Output | Content |
|---|---|
| `fig1_public_lb_progress` | public leaderboard score over my submissions |
| `fig2_target_heavy_tail` | the target is heavy-tailed |
| `fig3_error_concentration` | a small share of rows carries most squared error |
| `fig4_error_by_class` | error by building class |
| `fig5_calibration` | calibration by predicted-value bucket |
| `fig6_cv_vs_holdout` | CV, holdout and combined RMSE per model |
| `fig7_hedge_curve` | RMSE vs share of raw-target blend |
| `fig8_area_size_units` | the `AREA_SIZE` unit problem |
| `fig9_before_after_land_fix` | effect of the land-area fix |
| `fig10_subgroup_bias` | subgroup actual / predicted ratios with 95% intervals |
| `fig11a_top_features`, `fig11b_feature_groups` | permutation importance (dollar RMSE) |
| `fig12` | validation vs public score from the log |
| `fig13`, `fig14_material_bias_testset` | subgroup bias on the test set |
| `fig15_public_vs_private` | public vs private score of every submission |

Definitions used in the subgroup tables: `actual_over_pred = sum(y) / sum(pred)` (1 means unbiased, below 1 means over-predicted);
`flagged` = the 95% ratio-estimator interval excludes 1; `material` = flagged and the ratio differs from 1 by more than 1%.
Permutation importance shuffles a feature on a 20,000-row holdout sample (3 repeats) and reports the rise in dollar RMSE.

## 6. Language note

Some code comments, notebook notes and entries in `experiment_log.csv` (columns `features`, `validation`, `notes`, `ai_help`) are written in Chinese,
because that is the language I take notes in. They do not affect how the code runs. In `ai_help`, the Chinese entry
"Claude 写了这段代码" means "Claude wrote this code". All column names, code identifiers, outputs and this README are in English.
The CSV files are UTF-8; if Chinese characters look garbled in Excel, open the file as UTF-8 text.

## 7. Use of AI in the code

All notebooks were written with coding assistance from Claude (Anthropic). The `ai_help` column of `experiment_log.csv`
records this per experiment. The full AI-use statement is in the report.
