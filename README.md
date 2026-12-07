# Feature selection with metaheuristics for per-ticker extreme-drop classification

This repository compares **feature-selection algorithms** on a financial time-series classification task
(`Target_Extreme_Drop`, 10 tickers, 25 technical-indicator candidates). A separate model is trained **for every ticker**, and six
models (Logistic Regression, Decision Tree, Random Forest, SVM, GRU, LSTM) are evaluated with 30 random seeds. Five phases are compared:

| Phase | Script | What it does |
|---|---|---|
| Baseline | `models_per_ticker.py` | all features, no feature selection |
| PSO-GA | `pso_ga_feature_selection.py` | binary PSO move followed immediately by a GA step, per individual |
| GKSO | `gkso_feature_selection.py` | Genghis Khan Shark Optimizer |
| IGKSO | `igkso_feature_selection.py` | improved GKSO (OBL, population partitioning, diversity monitoring) |
| EH-NGO | `ehngo_feature_selection.py` | Elite-guided Hybrid Northern Goshawk Optimization |





## Data

* 10 tickers (`Ticker` = 0..9); 14,580 rows: **11,664 train / 2,916 test** (20 % test). Each ticker's test rows are the *later* part of its time series.
* The `_std` files hold z-scored features (used by LR, SVM, GRU, LSTM); the `_mxm` files hold min-max scaled features (used by DT, RF). In both, `day`, `month` and `year` are left unscaled;
  the scripts z-score them **per ticker with train statistics** for the `_std` models.
* Label `Target_Extreme_Drop` (1 = extreme drop). Train positive rate per ticker is 19-34 %.
* **Only tickers 1 and 7 have positive samples in their test sets** (60/204 and 156/216); the other 8 tickers have none. See *Notes* below.

## The evaluation protocol (shared by all scripts)

1. **One model per ticker** (`groupby('Ticker')`): train on that ticker's train rows, test on its test rows.
2. **Models** (fixed hyperparameters, no tuning, no class weighting):
   Logistic Regression (no regularisation, `C=inf`, lbfgs), Decision Tree (Gini), Random Forest (10 trees), SVM (RBF, `C=1`, `gamma='scale'`),
   and GRU / LSTM (PyTorch: one recurrent layer with 32 units, last time step, linear output, BCE-with-logits loss, Adam lr 3e-3, 25 epochs,
   batch 64, gradient clipping 5, threshold 0.5; every row is fed as a sequence of length 1).
3. **Metrics**: accuracy, precision, recall, F1 (positive class = 1). Precision / recall / F1 are **not evaluated for a ticker whose test set has no positives**
   (they are NaN and skipped when averaging); accuracy is always evaluated.
4. **Per seed**: every metric is averaged over the tickers (NaN skipped). With seeds 0..29 this gives 30 values per model and metric;
   the report shows their **mean and standard deviation** (sample std, n-1).

## Baseline (`models_per_ticker.py`)

Trains and tests all six models on **all** 25 candidate features plus `day`, `month`, `year`, per ticker, for seeds 0..29. DT / RF use the `_mxm` features, the rest `_std`.

## Feature selection (`*_feature_selection.py`)

All four scripts share the same pipeline and differ only in the optimiser.

**Search space.** 25 candidate features; the last 3 columns (`day`, `month`, `year`) are always kept and never selected; `Ticker` is the group key.
A candidate solution is a position in [0, 1]^25; feature *j* is selected when its value is > 0.5. A repair step then forces the subset size into **10-20 features**
(too many: drop the selected features with the lowest position values; too few: add the unselected ones with the highest values).

**Objective (training data only).** For a subset, per ticker a `TimeSeriesSplit(3)` is run on that ticker's train rows (train on the past, validate on the next block).
Four ML models - **LR, DT, RF, SVM** (seed 42; DT/RF on `_mxm`, LR/SVM on `_std`; GRU/LSTM excluded) - are fitted on every fold.
For each model the four metrics are averaged over folds, then over tickers (NaN skipped) and then over the four metrics; the objective is the **mean of the four model scores** (mean of means).
Folds with a single-class training part predict that class. The optimisers minimise `cost = 1 - fitness` (PSO-GA maximises the fitness directly).
Fitness values are cached, and the validation of the new subsets of a population runs in parallel (one task per subset x model).

**Runs and fairness.**

* **30 independent FS runs** (population initialisation seed = run index 0..29), 15 iterations each, no test data is touched.
* The population size of run *r* is a random integer in **[9, 22]** drawn from a stream seeded by *r* only, so run *r* has the **same size in every script**.
* All scripts use the same objective, the same size limits, the same seeds and the same final protocol. Equal population size and equal iterations do **not** mean equal numbers of fitness evaluations
  (requested per FS run, mean over the 30 runs, mean population 15.07):
  GKSO ~919 `N(1+4T)`, EH-NGO ~693 `N(1+3T)`, IGKSO ~482 `N(1+2T+1)`, PSO-GA ~467 `N(1+2T)`. Repeated subsets are served from the cache, so the number of distinct validations is lower.

**Three stages (all printed).**

1. *Stage 1*: the 30 FS runs.
2. *Stage 2*: the **final subset** = the most frequent features over the 30 subsets. A feature counts as frequent if it was selected in >= 50 % of the runs; the subset size is then forced into **9-22**
   (too few frequent features: add the next most frequent; too many: keep the most frequent; ties: fitness-weighted frequency, then column order).
3. *Stage 3*: the final subset (+ `day`, `month`, `year`) is tested with **30 random seeds (0..29)** on all six models (ML and DL), per ticker, with the protocol above.
   Every (seed, ticker, model) fit runs in a worker process (joblib).

### The four optimisers

| | One iteration | Main parameters |
|---|---|---|
| **PSO-GA** | every individual makes a binary-PSO move (sigmoid transfer) and the PSO-moved individual immediately goes through a GA step: tournament-selected mate among the personal bests, uniform crossover, bit-flip mutation. Both candidates are evaluated, the better one is kept (no separate PSO and GA phases) | inertia 0.9 -> 0.4, c1 = c2 = 2, v_max 4; tournament 3, crossover 0.9, mutation 0.05 |
| **GKSO** | four phases, each followed by boundary check, evaluation and greedy replacement: hunting, moving (toward the best), parabolic foraging, self-protection | m = 1.5, beta 1.2 -> 0.2 |
| **IGKSO** | opposition-based learning every K iterations; the population is split into a superior and an inferior group (fitness + cosine similarity to the best, dynamic sizes); superior group: enhanced moving (SBX, adaptive step s1); inferior group: enhanced foraging (subspace mask); then self-protection whose formula is chosen by the diversity measure nVOL, with the stagnation term U | K = 8, N_max = 0.5 N, n = 2 N1, LIM = 1e-6, SBX eta = 1 |
| **EH-NGO** | elite-guided exploration (guide = mean of the 5 fittest with prob. 10 %, else one random elite), exploitation (R = 0.02 (1 - t/T)), vertical crossover of two dimensions; out-of-bounds coordinates are guided toward the global best | elite pool 5, p(mean) 0.1 |

Implementation choices where the source material is silent: GKSO and IGKSO follow the equations of the presentation *GKSO and IGKSO Algorithm Analysis*
(IGKSO's `LIM`, `N_max`, `n` and the OBL period are not specified there and were set as above); for EH-NGO (Biomimetics 2025, 10, 747) the prey `P` is a random other individual, `rand` is uniform,
and the boundary rule (Eq. 10) is applied unconditionally. Each script's constants are at the top of the file.

## Statistical comparison (`wilcoxon_phases.py`)

For each model separately and each of the 10 pairs of phases, the per-seed score (mean of accuracy, precision, recall, F1) of the two phases is differenced **seed by seed** (30 paired values; not per ticker) and a
two-sided Wilcoxon signed-rank test is applied (zero differences dropped). If a precision, recall or F1 is `None` anywhere in a pair, that pair is compared on accuracy only (this never happened: the per-seed tables contain no `None`).
The per-seed results are copied into the script, so it needs no input file.






