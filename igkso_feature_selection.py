# IGKSO (improved GKSO) feature selection: 30 FS runs on TRAIN data -> most frequent features -> 30-seed test of 6 models.
# OBL, superior/inferior partition, enhanced moving + foraging, nVOL-switched self-protection.
# Data (working directory): X_train_std.csv, X_test_std.csv, X_train_mxm.csv, X_test_mxm.csv, y_train.csv, y_test.csv
# Full pipeline description: README.md

import random
import time
import warnings

import numpy as np
import pandas as pd
import torch                                                      # only used for the GRU / LSTM models
import torch.nn as nn
from joblib import Parallel, delayed                              # process-based parallelism
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit               # time-ordered CV folds (no shuffling)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")                                 # silence sklearn / numpy warnings (main process)

# ----------------------------------------------------------------------------- config
N_RUNS = 30                                                       # number of independent FS runs (population-init seed = run index)
N_SEEDS = 30                                                      # random seeds 0..29 of the final test evaluation
N_JOBS = -1                                                       # joblib worker processes (-1 = all cores)
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "SVM", "GRU", "LSTM"]  # the six models evaluated on the test set
METRICS = ["accuracy", "precision", "recall", "f1"]               # metrics that are averaged everywhere
VAL_MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "SVM"]  # ML models inside the FS objective (GRU / LSTM excluded)

# feature selection (IGKSO)
N_CAND = 25                                                       # selectable columns = everything between 'Ticker' and the last 3
N_FIXED = 3                                                       # last 3 columns (day, month, year): always kept, never selected
MIN_FEATS, MAX_FEATS = 10, 20                                     # size limit of the subset found in every FS run
FINAL_MIN_FEATS, FINAL_MAX_FEATS = 9, 22                          # size limit of the final consensus subset
FREQ_THRESHOLD = 0.5                                              # 'frequent' feature = selected in >= 50 % of the FS runs
CV_SPLITS = 3                                                     # TimeSeriesSplit folds per ticker (validation)
FS_SEED = 42                                                      # random seed of the validation models inside FS
POP_MIN, POP_MAX = 9, 22                                          # each FS run draws its population size from this range
MAX_ITER = 8                                                     # iterations; 2 evaluated steps each (+ OBL every K_OBL)
K_OBL = 8                                                         # opposition-based learning every 8 iterations
N_MAX_FRAC = 0.5                                                  # N_max = 0.5 * N (upper size of the superior group)
POOL_FACTOR = 2                                                   # the n = 2 * N1 fittest sharks enter the dual selection
LIM = 0.17                                                        # nVOL below this = population has collapsed
SBX_ETA = 1.0                                                     # distribution index of the simulated binary crossover
LB, UB = 0.0, 1.0                                                 # search-space bounds (one dimension per candidate feature)
BIN_THRESHOLD = 0.5                                               # position > 0.5  ->  feature selected
BETA_MAX, BETA_MIN = 1.2, 0.2                                     # range of beta (self-protection)
OMEGA0 = 1.0                                                      # w(0) of the step-size recursion
STAG_EPS = 1e-10                                                  # a coordinate that moves less than this is stagnating (U term)

# GRU / LSTM
HIDDEN = 32                                                       # recurrent units of GRU / LSTM
EPOCHS = 25                                                       # training epochs (fixed, no early stopping)
BATCH = 64                                                        # mini-batch size
LR = 3e-3                                                         # Adam learning rate
CLIP = 5.0                                                        # gradient-norm clipping
DEVICE = torch.device("cpu")                                      # CPU: several worker processes train small nets at once

DATE_COLS = ["day", "month", "year"]                              # raw date parts (z-scored per ticker later)
VERBOSE_FS = True                                                 # print every FS iteration
VERBOSE_EVAL = True                                               # print one line per (seed, ticker, model)

pd.set_option("display.width", 250)                               # print full tables, no truncation
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")


# ----------------------------------------------------------------------------- PyTorch GRU / LSTM
def set_seed(seed):                                               # seed python, numpy and torch (reproducibility)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class RNNNet(nn.Module):                                          # one recurrent layer (LSTM or GRU) + linear output
    def __init__(self, n_features, cell="lstm", hidden=HIDDEN):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU           # choose the recurrent cell
        self.rnn = rnn_cls(input_size=n_features, hidden_size=hidden, num_layers=1, batch_first=True)  # single layer; input (batch, seq, features)
        self.fc = nn.Linear(hidden, 1)                            # hidden state -> one logit

    def forward(self, x):                                         # x: (batch, seq_len, n_features)
        out, _ = self.rnn(x)                                      # hidden states of all time steps
        return self.fc(out[:, -1, :]).squeeze(-1)                 # last time step -> logit


class TorchRNNClassifier:                                         # sklearn-style wrapper: fit(X, y) / predict(X) on 2-D arrays
    def __init__(self, cell="lstm", seed=0):
        self.cell, self.seed = cell, seed

    @staticmethod
    def _to_tensor(X):                                            # 2-D array -> float32 tensor
        X = np.asarray(X, dtype=np.float32)
        return torch.tensor(X.reshape(X.shape[0], 1, X.shape[1]))  # every row becomes a sequence of length 1

    def fit(self, X, y):
        set_seed(self.seed)                                       # seed controls weight init and batch order
        Xt = self._to_tensor(X)
        self.net = RNNNet(Xt.shape[2], self.cell).to(DEVICE)      # fresh network for every fit
        g = torch.Generator()                                     # own generator -> seeded shuffling
        g.manual_seed(self.seed)
        loader = DataLoader(TensorDataset(Xt, torch.tensor(np.asarray(y), dtype=torch.float32)),  # shuffled mini-batches of (features, label)
                            batch_size=BATCH, shuffle=True, generator=g)
        opt = torch.optim.Adam(self.net.parameters(), lr=LR)      # Adam optimiser
        loss_fn = nn.BCEWithLogitsLoss()                          # binary cross-entropy on logits (no class weights)
        self.net.train()                                          # training mode
        for _ in range(EPOCHS):                                   # fixed number of epochs
            for xb, yb in loader:                                 # loop over mini-batches
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                loss_fn(self.net(xb), yb).backward()              # forward pass + backpropagation
                nn.utils.clip_grad_norm_(self.net.parameters(), CLIP)  # clip exploding gradients
                opt.step()                                        # update the weights
        return self

    def predict(self, X):
        self.net.eval()                                           # evaluation mode
        with torch.no_grad():                                     # no gradients needed for prediction
            logits = self.net(self._to_tensor(X).to(DEVICE))
            return (torch.sigmoid(logits) >= 0.5).long().cpu().numpy()  # probability >= 0.5  ->  class 1


# ----------------------------------------------------------------------------- models / metrics
MODEL_FEATURE_SET = {"LogisticRegression": "std", "DecisionTree": "mxm", "RandomForest": "mxm",  # feature file per model: mxm (min-max) for trees, std (z-score) for the rest
                     "SVM": "std", "GRU": "std", "LSTM": "std"}


def make_model(name, seed):                                       # all model hyperparameters are fixed here
    if name == "LogisticRegression":
        return LogisticRegression(C=np.inf, solver='lbfgs', max_iter=1000, random_state=seed)  # logistic regression without regularisation (C = inf)
    if name == "DecisionTree":
        return DecisionTreeClassifier(criterion='gini', random_state=seed)  # decision tree, Gini criterion, grown fully
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=10, random_state=seed)  # random forest with 10 trees
    if name == "SVM":
        return SVC(kernel='rbf', C=1, gamma='scale', random_state=seed)  # RBF-kernel SVM
    if name == "GRU":
        return TorchRNNClassifier("gru", seed=seed)               # GRU (PyTorch)
    if name == "LSTM":
        return TorchRNNClassifier("lstm", seed=seed)              # LSTM (PyTorch)
    raise ValueError(name)


def evaluate(y_true, y_pred):                                     # accuracy always; precision / recall / F1 only when positives exist
    res = {"accuracy": accuracy_score(y_true, y_pred)}            # accuracy is always defined
    if y_true.sum() > 0:                                          # are there positive samples in the true labels?
        res["precision"] = precision_score(y_true, y_pred, zero_division=0)  # 0 if the model predicts no positive at all
        res["recall"] = recall_score(y_true, y_pred, zero_division=0)  # share of the true positives that were found
        res["f1"] = f1_score(y_true, y_pred, zero_division=0)     # harmonic mean of precision and recall
    else:
        res.update(precision=np.nan, recall=np.nan, f1=np.nan)    # no positives -> these metrics are not evaluated (NaN)
    return res


def fmt(v):                                                       # print helper: NaN -> 'n/a'
    return "  n/a " if pd.isna(v) else f"{v:.4f}"


# ----------------------------------------------------------------------------- data
def load_ticker_data():                                           # read the 6 CSVs -> per-ticker train / test arrays (groupby Ticker)
    X_train_mxm = pd.read_csv('X_train_mxm.csv')                  # min-max scaled train features (used by DT / RF)
    X_test_mxm = pd.read_csv('X_test_mxm.csv')                    # min-max scaled test features
    X_train_std = pd.read_csv('X_train_std.csv')                  # z-scored train features (LR / SVM / GRU / LSTM)
    X_test_std = pd.read_csv('X_test_std.csv')                    # z-scored test features
    y_train = pd.read_csv('y_train.csv').iloc[:, 0].astype(int)   # train labels as an integer vector
    y_test = pd.read_csv('y_test.csv').iloc[:, 0].astype(int)     # test labels as an integer vector

    assert len(X_train_std) == len(X_train_mxm) == len(y_train)   # files must line up row by row (train)
    assert len(X_test_std) == len(X_test_mxm) == len(y_test)      # files must line up row by row (test)
    assert (X_train_std['Ticker'].values == X_train_mxm['Ticker'].values).all()  # std and mxm rows belong to the same tickers
    assert (X_test_std['Ticker'].values == X_test_mxm['Ticker'].values).all()  # same check for the test files

    cols = list(X_train_std.columns)                              # column layout: Ticker, 25 candidates, day, month, year
    assert cols == list(X_train_mxm.columns)                      # std and mxm files have the same columns
    assert cols[0] == 'Ticker' and cols[-N_FIXED:] == DATE_COLS, "expected: Ticker first, day/month/year last"  # check the expected layout
    cand = cols[1:-N_FIXED]                                       # names of the 25 selectable features
    assert len(cand) == N_CAND, f"expected {N_CAND} candidate columns, found {len(cand)}"  # exactly 25 candidates expected
    features = cand + DATE_COLS                                   # model columns ('Ticker' is dropped: constant inside a ticker)

    T = {}                                                        # ticker -> its train / test arrays
    for ticker, tr_std in X_train_std.groupby('Ticker'):          # one separate model per ticker
        te_std = X_test_std[X_test_std['Ticker'] == ticker]       # this ticker's test rows
        tr_mxm = X_train_mxm.loc[tr_std.index]                    # same train rows from the min-max file
        te_mxm = X_test_mxm.loc[te_std.index]                     # same test rows from the min-max file
        assert pd.to_datetime(tr_std[["year", "month", "day"]]).is_monotonic_increasing, f"ticker {ticker}: unsorted"  # rows must be chronological (needed by TimeSeriesSplit)

        tr_s, te_s = tr_std[features].copy(), te_std[features].copy()  # work on copies of the z-scored frames
        mu, sd = tr_s[DATE_COLS].mean(), tr_s[DATE_COLS].std(ddof=0).replace(0, 1.0)  # train-only mean / std of the date parts (std 0 -> 1)
        tr_s[DATE_COLS] = (tr_s[DATE_COLS] - mu) / sd             # z-score day / month / year (they are raw in the files)
        te_s[DATE_COLS] = (te_s[DATE_COLS] - mu) / sd             # test uses the TRAIN statistics (no leakage)

        T[ticker] = {"std_tr": tr_s.values, "std_te": te_s.values,  # arrays: std / mxm features and labels of this ticker
                     "mxm_tr": tr_mxm[features].values, "mxm_te": te_mxm[features].values,
                     "ytr": y_train.loc[tr_std.index].values, "yte": y_test.loc[te_std.index].values}
    return T, cand                                                # per-ticker data + candidate names


def build_fs_data(T):                                             # stack all tickers' TRAIN rows for validation (test data is never used)
    Xs, Xm, y, splits, start = [], [], [], [], 0                  # stacked arrays + per-ticker row ranges and folds
    for ticker, d in T.items():                                   # loop over tickers
        n = len(d["ytr"])                                         # number of train rows of this ticker
        folds = list(TimeSeriesSplit(n_splits=CV_SPLITS).split(np.arange(n)))  # expanding-window folds: train on the past, validate on the next block
        splits.append((start, start + n, folds))                  # row range of this ticker + its folds
        Xs.append(d["std_tr"]), Xm.append(d["mxm_tr"]), y.append(d["ytr"])  # std rows feed LR / SVM, mxm rows feed DT / RF
        start += n                                                # next ticker starts after this one
    return {"std": np.vstack(Xs), "mxm": np.vstack(Xm), "y": np.concatenate(y), "splits": splits}  # one stacked array per feature set (joblib can memory-map them)


# ----------------------------------------------------------------------------- validation (runs in worker processes)
def validation_worker(mask, name, X, y, splits):                  # score of ONE model on ONE feature subset (runs in a worker)
    warnings.simplefilter("ignore")                               # workers do not inherit the main warning filter
    cols = np.r_[np.flatnonzero(mask), np.arange(N_CAND, N_CAND + N_FIXED)]  # selected candidates + the 3 always-kept date columns
    ticker_metrics = []                                           # one metric vector per ticker
    for start, end, folds in splits:                              # loop over tickers
        Xt, yt = X[start:end][:, cols], y[start:end]              # this ticker's train rows, selected columns only
        fold_metrics = []                                         # one metric vector per fold
        for tr, va in folds:                                      # loop over the time-series folds
            y_fit = yt[tr]                                        # labels of the fold's training part
            if len(np.unique(y_fit)) < 2:                         # early fold with a single class: nothing to fit
                pred = np.full(len(va), y_fit[0])                 # predict that class for the whole validation part
            else:
                pred = make_model(name, FS_SEED).fit(Xt[tr], y_fit).predict(Xt[va])  # fit on the past, predict the next block
            r = evaluate(yt[va], pred)                            # 4 metrics of this fold (NaN if no positives)
            fold_metrics.append([r[m] for m in METRICS])          # collect the fold's metrics
        ticker_metrics.append(np.nanmean(np.array(fold_metrics), axis=0))  # mean over the folds (NaN skipped)
    overall = np.nanmean(np.array(ticker_metrics), axis=0)        # mean over the tickers (NaN skipped)
    return float(np.nanmean(overall))                             # mean of the 4 metrics = score of this model


def validate_subsets(parallel, fs, masks):                        # objective of each subset = mean of the 4 ML models' scores
    tasks = [delayed(validation_worker)(m, name, fs[MODEL_FEATURE_SET[name]], fs["y"], fs["splits"])  # one parallel task per (subset, model) pair
             for m in masks for name in VAL_MODELS]
    scores = np.array(parallel(tasks)).reshape(len(masks), len(VAL_MODELS))  # run all tasks in parallel -> (subsets x models)
    return scores.mean(axis=1).tolist()                           # mean of the model scores = fitness (higher is better)


# ----------------------------------------------------------------------------- IGKSO building blocks
def repair(mask, score):                                          # force the subset size into MIN_FEATS..MAX_FEATS
    mask = mask.astype(bool).copy()                               # work on a copy
    n = int(mask.sum())                                           # number of selected features
    if n > MAX_FEATS:                                             # too many: drop the lowest-score selected features
        on = np.flatnonzero(mask)                                 # indices of the selected features
        mask[on[np.argsort(score[on])[:n - MAX_FEATS]]] = False   # unselect the weakest ones
    elif n < MIN_FEATS:                                           # too few: add the highest-score unselected features
        off = np.flatnonzero(~mask)                               # indices of the unselected features
        mask[off[np.argsort(-score[off])[:MIN_FEATS - n]]] = True  # select the strongest ones
    return mask


def to_mask(pos, rng):                                            # continuous position -> feature subset
    return repair(pos > BIN_THRESHOLD, pos + 1e-9 * rng.random(pos.shape))  # threshold, then repair; tiny noise breaks ties randomly


# ---- hunting phase: opposition-based learning
def opposition_update(X):                                         # OBL: mirror every shark inside the population's bounding box
    return X.max(axis=0)[None, :] + X.min(axis=0)[None, :] - X    # u + l - X per dimension


# ---- hybrid population partitioning
def cosine_to_best(P, xbest):                                     # cosine similarity of every shark to the best
    return (P @ xbest) / (np.linalg.norm(P, axis=1) * np.linalg.norm(xbest) + 1e-12)  # dot product / product of the norms


def subpop_sizes(N, t, T):                                        # dynamic group sizes: N1 superior, N2 dissimilar
    n_max = int(round(N_MAX_FRAC * N))                            # maximum size of the superior group
    n1 = n_max - int(np.ceil(0.1 * N * (t / T) ** 2))             # superior group shrinks over time
    n1 = int(np.clip(n1, 2, N - 1))                               # keep both groups non-empty
    n2 = int(round(n1 - (0.6 * n1 - 0.2 * n1 * t / T)))           # dissimilar share grows from 40 % to 60 % of N1
    n2 = int(np.clip(n2, 1, n1 - 1))                              # at least 1 and fewer than N1
    return n1, n2


def partition(X, cost, t, T):                                     # dual selection: fitness + cosine similarity -> superior / inferior
    N = len(X)
    n1, n2 = subpop_sizes(N, t, T)                                # sizes of this iteration
    order = np.argsort(cost, kind="stable")                       # sharks sorted best first
    n = min(N, POOL_FACTOR * n1)                                  # size of the top-fitness pool
    pool = order[:n]                                              # the n fittest sharks
    sim = cosine_to_best(X[pool], X[order[0]])                    # similarity of the pool to the global best
    dis_local = np.argsort(sim, kind="stable")[:n2]               # the N2 least similar = dissimilar group
    keep = np.ones(n, dtype=bool)                                 # pool members not in the dissimilar group
    keep[dis_local] = False
    dis = pool[dis_local]                                         # dissimilar sharks
    similar = pool[keep][:n1 - n2]                                # best N1-N2 of the rest = similar group
    sup = np.concatenate([similar, dis])                          # superior = similar + dissimilar
    inf = np.setdiff1d(np.arange(N), sup)                         # everyone else = inferior
    return {"sup": sup, "similar": similar, "dis": dis, "inf": inf, "best": int(order[0]),
            "dis_best": int(dis[np.argmin(cost[dis])]), "n1": n1, "n2": n2}


# ---- enhanced moving phase (Superior subpopulation)
def sbx_beta(rand):                                               # SBX spread factor beta_u
    return np.where(rand < 0.5, (2.0 * rand) ** (1.0 / (1.0 + SBX_ETA)),
                    (1.0 / (2.0 - 2.0 * rand)) ** (1.0 / (1.0 + SBX_ETA)))


def sbx_offspring(xbest, xdis, beta_u):                           # SBX between the best and the best dissimilar shark
    return (0.5 * ((1.0 + beta_u) * xbest + (1.0 - beta_u) * xdis),
            0.5 * ((1.0 + beta_u) * xdis + (1.0 - beta_u) * xbest))


def adaptive_step_s1(cost_i, cost_all, t, T):                     # step size s1: better sharks take larger steps
    fmax, fmin = cost_all.max(), cost_all.min()                   # worst and best cost
    ratio = (fmax - cost_i) / (fmax - fmin) if fmax > fmin else np.ones_like(cost_i)  # normalised cost (guarded against equal costs)
    return ratio ** ((t / T) ** 2)                                # exponent grows with the iteration


def moving_good_update(base, s1, xr1, xr2):                       # enhanced moving: base vector + step * difference of two sharks
    return base + s1 * (xr1 - xr2)


# ---- enhanced foraging phase (Inferior subpopulation)
def omega_next(omega):                                            # recursion |w(t+1)| = |1 - 2 w(t)^4|
    return abs(1.0 - 2.0 * omega ** 4)


def foraging_step_size(t, T, w_next):                             # step size p of the foraging phase
    q = t / T
    return 2.0 * (1.0 - q ** 0.25 + abs(w_next) * (q ** 0.25 - q ** 3))


def r21_coeff(t, T):                                              # weight r21 of the pull toward a good shark
    q = t / T
    return 0.2 + (1.0 - q) ** 0.25 if q < 0.5 else 0.2 + 0.3 * q ** 2


def foraging_bad_update(Xbad, Xgood_rand, Xr1, Xr2, z, r21, p1):  # enhanced foraging of the inferior group (subspace search)
    return Xbad + z * r21 * (Xgood_rand - Xbad) + z * p1 ** 2 * (Xr1 - Xr2)


# ---- self-protection with diversity monitoring
def nvol(X):                                                      # population diversity: hypervolume ratio (computed in log space)
    spread = np.maximum(np.abs((X.max(axis=0) - X.min(axis=0)) / 2.0), 1e-300)  # half-range per dimension (never zero)
    log_vpop = 0.5 * np.sum(np.log(spread))                       # log of the population volume
    log_vlim = 0.5 * X.shape[1] * np.log(abs(UB - LB))            # log of the whole search-space volume
    return float(np.exp(log_vpop - log_vlim))                     # nVOL = V_pop / V_lim


def self_protection_rho(t, T, rand):                              # rho of the self-protection phase
    beta = BETA_MIN + (BETA_MAX - BETA_MIN) * (1.0 - (t / T) ** 3) ** 2
    alpha = abs(beta * np.sin(3.0 * np.pi / 2.0 + np.sin(3.0 * np.pi / 2.0 * beta)))
    return alpha * (2.0 * rand - 1.0)


def k3_coeff(t, T, rand):                                         # k3 shrinks with the iteration
    return (-1.0 + 2.0 * rand) * (1.0 - (t / T) ** 0.25)


def k4_std(t, T):                                                 # std of k4 shrinks to 0
    return float(np.sqrt(1.0 - (t / T) ** 2))


def sine_cosine_coeffs(t, T, l1):                                 # a4..a7: deterministic sine / cosine schedules
    ang = np.pi * t / T
    a4 = l1 * 2.0 * (0.5 + 0.5 * np.sin(ang)) + (1.0 - l1)
    a5 = l1 * (0.5 + 0.5 * (1.0 - np.cos(np.pi * t / (2.0 * T)))) + (1.0 - l1)
    a6 = l1 * (0.5 + 0.5 * np.cos(ang)) + (1.0 - l1)
    a7 = l1 * 2.0 * (0.5 + 0.5 * (1.0 - np.sin(ang))) + (1.0 - l1)
    return a4, a5, a6, a7


def self_protection_igkso(X, Xgood1, Xk1, Xu1, Xu2, X1, X2, k3, k4, rho, a4, a5, a6, a7, escape):  # self-protection: diversity switch + stagnation term U
    if escape:                                                    # collapsed population (nVOL < LIM): escape formula
        core = X + k3 * a4 * (Xgood1 - Xk1) + a5 * (Xu1 - Xu2)    # start from the shark itself
    else:
        core = Xgood1 + k3 * a7 * (Xgood1 - Xk1) + a5 * (Xu1 - Xu2) / 2.0  # otherwise converge toward a top-5 shark
    U = (np.abs(core - X) < STAG_EPS).astype(float)               # U = 1 where the move is negligible (stagnation)
    return core + k4 * rho * (a6 * (X2 - X1)) * U                 # add the random difference vector only where U = 1


def population_size(run):                                         # random size in [POP_MIN, POP_MAX], fixed by the run index
    return int(np.random.default_rng(10_000 + run).integers(POP_MIN, POP_MAX + 1))  # own seeded stream -> same size in every script


def igkso_select(run, parallel, fs, cache, cand):                 # one complete IGKSO feature-selection run
    rng = np.random.default_rng(run)                              # all randomness of this run is seeded by the run index
    N, D, T = population_size(run), N_CAND, MAX_ITER              # population size, dimensions, iterations
    tag = f"[FS run {run:2d}]"                                    # log prefix

    def fitness_of(masks):                                        # fitness of a batch of subsets: cached, new ones validated in parallel
        keys = [m.astype(np.uint8).tobytes() for m in masks]      # hashable key of every subset
        todo = {}                                                 # subsets that are not in the cache yet
        for k, m in zip(keys, masks):
            if k not in cache and k not in todo:                  # skip cached and duplicate subsets
                todo[k] = m
        if todo:
            vals = validate_subsets(parallel, fs, list(todo.values()))  # validate the new subsets in parallel
            cache.update(zip(todo.keys(), vals))                  # remember their fitness
        return np.array([cache[k] for k in keys]), len(todo)      # fitness per subset + number of new evaluations

    def evaluate_positions(P):                                    # positions -> subsets -> cost
        masks = np.array([to_mask(p, rng) for p in P])            # binarise every position (threshold + repair)
        fit, n_new = fitness_of(masks)
        return masks, 1.0 - fit, n_new                            # cost = 1 - fitness (the algorithm minimises)

    X = rng.uniform(LB, UB, size=(N, D))                          # random start inside the box
    masks, cost, n_new = evaluate_positions(X)
    b = int(np.argmin(cost))                                      # index of the lowest-cost individual
    best = {"X": X[b].copy(), "cost": float(cost[b]), "mask": masks[b].copy()}  # global best: position, cost, subset
    init_fitness = 1.0 - best["cost"]                             # fitness of the best random start
    if VERBOSE_FS:                                                # progress line
        print(f"{tag} init                  | best fitness {init_fitness:.4f} | mean {1 - cost.mean():.4f} | "
              f"#feat(best) {int(best['mask'].sum()):2d} | new evals {n_new}", flush=True)

    def apply_phase(name, t, Xnew, info=""):                      # boundary check -> evaluation -> greedy replacement
        Xnew = np.clip(Xnew, LB, UB)                              # boundary check: clip to [lb, ub]
        m_new, c_new, n_new = evaluate_positions(Xnew)            # evaluate the candidate positions
        better = c_new < cost                                     # greedy: accept only improvements
        X[better], masks[better], cost[better] = Xnew[better], m_new[better], c_new[better]  # replace the individuals that improved
        b = int(np.argmin(cost))                                  # index of the lowest-cost individual
        if cost[b] < best["cost"]:                                # new global best?
            best.update(X=X[b].copy(), cost=float(cost[b]), mask=masks[b].copy())  # store the new global best
        if VERBOSE_FS:                                            # progress line
            print(f"{tag} iter {t:2d}/{T} {name:18s} | best fitness {1 - best['cost']:.4f} | mean {1 - cost.mean():.4f} | "
                  f"#feat(best) {int(best['mask'].sum()):2d} | improved {int(better.sum()):2d}/{N} | new evals {n_new}"
                  f"{info}", flush=True)

    omega, n_escape = OMEGA0, 0                                   # w recursion state, escape-iteration counter
    for t in range(1, T + 1):
        if t % K_OBL == 0:                                        # every K_OBL iterations ...
            apply_phase("hunting (OBL)", t, opposition_update(X))  # ... OBL replaces the random hunting phase

        part = partition(X, cost, t, T)                           # split into superior / inferior groups
        sup, inf, n_sup, n_inf = part["sup"], part["inf"], len(part["sup"]), len(part["inf"])  # index sets and sizes
        Xbest, Xdis = X[part["best"]], X[part["dis_best"]]        # global best and best of the dissimilar group
        Xnew = np.empty_like(X)                                   # new positions of all sharks

        beta_u = sbx_beta(rng.random((n_sup, D)))                 # SBX random spread factors
        xb_sbx, xd_sbx = sbx_offspring(Xbest[None, :], Xdis[None, :], beta_u)  # two SBX offspring
        pick = rng.integers(0, 3, size=n_sup)                     # random base: X_i, best-SBX or dissimilar-SBX
        base = np.stack([X[sup], xb_sbx, xd_sbx])[pick, np.arange(n_sup)]  # base vector of every superior shark
        base[sup == part["best"]] = Xbest                         # the global best uses itself as base
        r1 = rng.integers(0, n_sup, size=n_sup)                   # two different random superior sharks
        r2 = (r1 + rng.integers(1, n_sup, size=n_sup)) % n_sup    # (second one differs from the first)
        s1 = adaptive_step_s1(cost[sup], cost, t, T)[:, None]     # step size per shark
        Xnew[sup] = moving_good_update(base, s1, X[sup[r1]], X[sup[r2]])  # STEP A1: enhanced moving of the superior group

        omega = omega_next(omega)                                 # update w once per iteration
        p1 = foraging_step_size(t, T, omega) / 2.0                # p1 = p / 2 (range [0, 1])
        if n_inf:                                                 # inferior group exists
            z = (rng.random((n_inf, D)) < 0.5).astype(float)      # random binary mask of active dimensions
            Xgood_rand = X[sup[rng.integers(0, n_sup, size=n_inf)]]  # a random superior shark
            q1 = rng.integers(0, N, size=n_inf)                   # two different random sharks
            q2 = (q1 + rng.integers(1, N, size=n_inf)) % N        # (second one differs from the first)
            Xnew[inf] = foraging_bad_update(X[inf], Xgood_rand, X[q1], X[q2], z, r21_coeff(t, T), p1)  # STEP A2: enhanced foraging of the inferior group
        apply_phase("moving+foraging", t, Xnew, f" | N1={part['n1']} (dissimilar {part['n2']}) N-N1={n_inf}")  # evaluate + greedy replacement of step A

        vol = nvol(X)                                             # STEP B: diversity of the population
        escape = vol < LIM                                        # collapsed population -> escape formula
        n_escape += int(escape)                                   # count escape iterations
        top = np.argsort(cost, kind="stable")[:min(5, N)]         # the five best sharks
        Xgood1 = X[top[rng.integers(0, len(top), size=N)]]        # a random one of the top five per shark
        rho = self_protection_rho(t, T, rng.random((N, 1)))       # draw the self-protection coefficients
        k3 = k3_coeff(t, T, rng.random((N, 1)))
        k4 = rng.normal(0.0, k4_std(t, T), size=(N, 1))           # k4 ~ N(0, sigma^2), sigma shrinks to 0
        l1 = rng.integers(0, 2, size=(N, 1)).astype(float)        # binary switch l1 in {0, 1}
        a4, a5, a6, a7 = sine_cosine_coeffs(t, T, l1)
        X1 = rng.uniform(LB, UB, size=(N, D))                     # random points of the search space
        X2 = rng.uniform(LB, UB, size=(N, D))
        Xu1 = X[rng.integers(0, N, size=N)]                       # random members of the population
        Xu2 = X[rng.integers(0, N, size=N)]
        l2 = rng.integers(0, 2, size=(N, 1)).astype(float)
        Xp = X[rng.integers(0, N, size=N)]                        # random member of the population
        Xk1 = l2 * (X - Xp) + Xp                                  # newly generated individual
        apply_phase("self-protection", t, self_protection_igkso(X, Xgood1, Xk1, Xu1, Xu2, X1, X2, k3, k4, rho,  # evaluate + greedy replacement of step B
                                                                 a4, a5, a6, a7, escape),
                    f" | nVOL {vol:.2e} -> {'escape' if escape else 'convergence'} formula")

    mask, best_fit = best["mask"].copy(), 1.0 - best["cost"]      # final subset of this run and its fitness
    assert MIN_FEATS <= mask.sum() <= MAX_FEATS                   # the size limit holds
    return {"run": run, "pop_size": N, "mask": mask, "fitness": best_fit, "init_fitness": init_fitness, "n_escape": n_escape,  # result row of this FS run
            "n_features": int(mask.sum()), "features": [cand[i] for i in np.flatnonzero(mask)]}


# ----------------------------------------------------------------------------- evaluation (runs in worker processes)
def fit_eval(name, seed, ticker, Xtr, ytr, Xte, yte):             # train one model on one ticker, score it on the test rows (worker)
    warnings.simplefilter("ignore")                               # workers do not inherit the main warning filter
    if name in ("GRU", "LSTM"):                                   # deep models only
        torch.set_num_threads(1)                                  # 1 thread per worker (no CPU oversubscription)
    model = make_model(name, seed)                                # fresh model with this evaluation seed
    model.fit(Xtr, ytr)                                           # train on the ticker's train rows
    pred = model.predict(Xte)                                     # predict the ticker's test rows
    r = evaluate(yte, pred)                                       # test metrics of this ticker
    return {"model": name, "seed": seed, "ticker": ticker, "n_test": len(yte), "n_pos_test": int(yte.sum()),  # one result row
            "n_pred_pos": int(pred.sum()), **r}


# ----------------------------------------------------------------------------- main
def consensus_subset(fs_rows, cand):                              # final subset = most frequent features over the FS runs
    masks = np.array([r["mask"] for r in fs_rows], dtype=bool)    # (runs x 25) 0/1 matrix of the FS subsets
    fits = np.array([r["fitness"] for r in fs_rows])              # fitness reached by each run
    freq = masks.sum(axis=0)                                      # how many runs selected each feature
    wfreq = (masks * fits[:, None]).sum(axis=0)                   # fitness-weighted frequency (tie-breaker)
    order = np.lexsort((np.arange(len(cand)), -wfreq, -freq))     # rank: frequency, then weighted frequency, then column order
    n_frequent = int((freq >= FREQ_THRESHOLD * len(fs_rows)).sum())  # features chosen in at least half of the runs
    k = int(np.clip(n_frequent, FINAL_MIN_FEATS, FINAL_MAX_FEATS))  # final subset size forced into 9..22
    mask = np.zeros(len(cand), dtype=bool)                        # start with nothing selected
    mask[order[:k]] = True                                        # keep the k most frequent features
    return mask, freq, wfreq, order, n_frequent, k


def main():                                                       # three stages: FS runs -> consensus subset -> test evaluation
    T, cand = load_ticker_data()                                  # per-ticker train / test arrays + candidate names
    fs = build_fs_data(T)                                         # stacked train data + CV folds for the FS objective
    fixed = np.arange(N_CAND, N_CAND + N_FIXED)                   # column indices of the 3 always-kept date columns

    print(f"torch {torch.__version__} | N_JOBS={N_JOBS} | FS runs (population-init seeds) 0..{N_RUNS - 1} | "
          f"final-evaluation seeds 0..{N_SEEDS - 1} | models: {MODELS}")
    print(f"Candidates for FS ({N_CAND}): {cand}")
    print(f"Always kept: first column 'Ticker' (group key) + {DATE_COLS}")
    print(f"IGKSO: {POP_MIN}-{POP_MAX} sharks (random per run), {MAX_ITER} iterations (OBL every {K_OBL}; superior: enhanced moving, inferior: "
          f"enhanced foraging; then self-protection, escape formula if nVOL < {LIM}), bounds [{LB}, {UB}], "
          f"select if position > {BIN_THRESHOLD}, {MIN_FEATS}-{MAX_FEATS} features, "
          f"TimeSeriesSplit({CV_SPLITS}), validation models LR/DT/RF/SVM (seed {FS_SEED})\n")
    print(f"Final subset: most frequent features over the {N_RUNS} FS runs (frequent = selected in >= {FREQ_THRESHOLD:.0%} "
          f"of the runs), {FINAL_MIN_FEATS}-{FINAL_MAX_FEATS} features\n")
    for t, d in T.items():                                        # print sizes per ticker (warn if no test positives)
        print(f"ticker {t}: train {len(d['ytr'])} (pos {d['ytr'].sum()}) | test {len(d['yte'])} (pos {d['yte'].sum()})"
              + ("  <- no positives in test: precision/recall/F1 skipped" if d['yte'].sum() == 0 else ""))

    cache, fs_rows, results = {}, [], []                          # fitness cache, FS results, test-result rows
    t0 = time.time()                                              # start of the timer
    with Parallel(n_jobs=N_JOBS) as parallel:                     # one worker pool shared by all stages
        print("\n" + "#" * 110)
        print(f"STAGE 1: {N_RUNS} feature-selection runs (IGKSO), training data only - no test evaluation")
        print("#" * 110)
        for run in range(N_RUNS):                                 # STAGE 1: independent FS runs (training data only)
            print("\n" + "=" * 110)
            print(f"FS RUN {run}: IGKSO (population init seed {run}, population size {population_size(run)})")
            print("=" * 110)

            sel = igkso_select(run, parallel, fs, cache, cand)    # run IGKSO once -> best subset of this run
            fs_rows.append(sel)                                   # keep the subset found in this run
            print(f"[FS run {run:2d}] SELECTED {sel['n_features']} features | best of initial population "
                  f"{sel['init_fitness']:.4f} -> final (IGKSO) {sel['fitness']:.4f} | escape formula in "
                  f"{sel['n_escape']}/{MAX_ITER} iterations\n               {sel['features']}")
            print(f"               elapsed {time.time() - t0:.0f}s | cached fitness values {len(cache)}", flush=True)

        final_mask, freq, wfreq, order, n_frequent, k = consensus_subset(fs_rows, cand)  # STAGE 2: most frequent features -> final subset
        rank = np.empty(len(cand), dtype=int)                     # rank of every feature by frequency
        rank[order] = np.arange(1, len(cand) + 1)                 # rank 1 = most frequent
        freq_df = pd.DataFrame({"feature": cand, "times_selected": freq, "share": freq / len(fs_rows),  # frequency table (printed below)
                                "fitness_weighted": wfreq, "rank": rank,
                                "in_final_subset": np.where(final_mask, "yes", "")}).sort_values("rank")
        final_features = [cand[i] for i in np.flatnonzero(final_mask)]  # names of the final features
        print("\n" + "#" * 110)
        print(f"STAGE 2: final subset = most frequent features over the {len(fs_rows)} FS subsets")
        print("#" * 110)
        print(freq_df.to_string(index=False))
        print(f"\n{n_frequent} features were selected in >= {FREQ_THRESHOLD:.0%} of the runs -> final subset size {k} "
              f"(limits {FINAL_MIN_FEATS}-{FINAL_MAX_FEATS})")
        print(f"FINAL SUBSET ({k} features): {final_features}\n   always kept: first column 'Ticker' (group key) + {DATE_COLS}")
        cols = np.r_[np.flatnonzero(final_mask), fixed]           # final subset + date columns (used for every test fit)

        print("\n" + "#" * 110)
        print(f"STAGE 3: final subset evaluated on the test data with {N_SEEDS} random seeds (0..{N_SEEDS - 1}) | models {MODELS}")
        print("#" * 110)
        heavy_first = [m for m in ("LSTM", "GRU", "RandomForest", "SVM", "LogisticRegression", "DecisionTree") if m in MODELS]  # slowest models first -> better load balance
        for seed in range(N_SEEDS):                               # STAGE 3: test the final subset with seeds 0..29
            tasks = [delayed(fit_eval)(name, seed, ticker, d[f"{MODEL_FEATURE_SET[name]}_tr"][:, cols], d["ytr"],  # one parallel task per (model, ticker)
                                       d[f"{MODEL_FEATURE_SET[name]}_te"][:, cols], d["yte"])
                     for name in heavy_first for ticker, d in T.items()]
            seed_rows = parallel(tasks)                           # fit and test everything of this seed in parallel
            seed_rows.sort(key=lambda r: (MODELS.index(r["model"]), r["ticker"]))  # tidy order: model, then ticker
            results += seed_rows                                  # collect the rows of all seeds
            if VERBOSE_EVAL:                                      # optional per-(seed, ticker, model) lines
                for r in seed_rows:
                    print(f"  seed {seed:2d} | ticker {r['ticker']} | {r['model']:18s} | pos {r['n_pos_test']:3d} | "
                          f"pred_pos {r['n_pred_pos']:3d} | acc {fmt(r['accuracy'])} | prec {fmt(r['precision'])} "
                          f"| rec {fmt(r['recall'])} | f1 {fmt(r['f1'])}")
            avg = pd.DataFrame(seed_rows).groupby("model")[METRICS].mean().reindex(MODELS)  # per-seed result = mean over the tickers (NaN skipped)
            print(f"\n--- seed {seed}: average over tickers | elapsed {time.time() - t0:.0f}s ---")
            print(avg.to_string(), flush=True)

    print("\n\n" + "#" * 110)
    print("FINAL REPORT")
    print("#" * 110)

    fs_df = pd.DataFrame(fs_rows)                                 # table of the FS runs
    print("\nFS SUBSETS (one per FS run; training data only, no test evaluation)")
    print(fs_df[["run", "pop_size", "init_fitness", "fitness", "n_features", "n_escape"]].rename(
        columns={"init_fitness": "fitness_init_best", "fitness": "fitness_IGKSO",
                 "n_escape": "escape_iters"}).to_string(index=False))
    for _, r in fs_df.iterrows():
        print(f"  run {int(r['run']):2d} ({int(r['n_features'])}): {r['features']}")
    print(f"\nIGKSO fitness over the {N_RUNS} runs: mean {fs_df['fitness'].mean():.4f} | std {fs_df['fitness'].std(ddof=1):.4f}"
          f" | #features: mean {fs_df['n_features'].mean():.1f}")
    print(f"\nFINAL SUBSET ({k} features, most frequent over the {N_RUNS} FS runs): {final_features}")

    runs = pd.DataFrame(results)                                  # all test rows (seed x ticker x model)
    per_seed = runs.groupby(["model", "seed"])[METRICS].mean().reset_index()  # mean over tickers for every (model, seed)
    per_seed["model"] = pd.Categorical(per_seed["model"], MODELS, ordered=True)
    per_seed = per_seed.sort_values(["model", "seed"])
    print("\n" + "=" * 110)
    print("RESULTS PER SEED (each value = average over tickers; precision/recall/F1 skip no-positive tickers)")
    print("=" * 110)
    print(per_seed.to_string(index=False))

    per_ticker = runs.groupby(["model", "ticker"]).agg(           # mean over seeds for every (model, ticker)
        n_test=("n_test", "first"), n_pos_test=("n_pos_test", "first"),
        **{m: (m, "mean") for m in METRICS}).reset_index()
    per_ticker["model"] = pd.Categorical(per_ticker["model"], MODELS, ordered=True)
    print("\n" + "=" * 110)
    print("RESULTS PER TICKER (mean over the seeds; NaN = no positives in test, metric not evaluated)")
    print("=" * 110)
    print(per_ticker.sort_values(["model", "ticker"]).to_string(index=False))

    g = per_seed.groupby("model", observed=True)[METRICS]         # group the per-seed results by model
    mean_df, std_df = g.mean(), g.std(ddof=1)                     # mean and sample std over the 30 seeds
    print("\n" + "=" * 110)
    print(f"OVERALL SUMMARY: mean and std over {N_SEEDS} seeds (one common final subset)")
    print("=" * 110)
    print("\nMean:\n" + mean_df.to_string())
    print("\nStd:\n" + std_df.to_string())
    print("\nMean ± Std:")
    print(pd.DataFrame({m: [f"{mean_df.loc[k, m]:.4f} ± {std_df.loc[k, m]:.4f}" for k in mean_df.index]
                        for m in METRICS}, index=mean_df.index).to_string())
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":                                        # entry point (required for multiprocessing on Windows / macOS)
    main()
