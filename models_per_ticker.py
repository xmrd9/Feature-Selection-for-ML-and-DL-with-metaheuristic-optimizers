# Baseline (no feature selection): 6 models trained per ticker on ALL features, tested with 30 random seeds.
# Data (working directory): X_train_std.csv, X_test_std.csv, X_train_mxm.csv, X_test_mxm.csv, y_train.csv, y_test.csv
# Full pipeline description: README.md

import random
import time
import warnings

import numpy as np
import pandas as pd
import torch                                                      # only used for the GRU / LSTM models
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")                                 # silence sklearn / numpy warnings (main process)

# ----------------------------------------------------------------------------- config
N_SEEDS = 30                                                      # random seeds 0..29 (weight init / shuffling / tree randomness)
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "SVM", "GRU", "LSTM"]  # the six models evaluated on the test set
METRICS = ["accuracy", "precision", "recall", "f1"]               # metrics that are averaged everywhere
VERBOSE_EVAL = False                                              # True: also print one line per (seed, ticker, model)

HIDDEN = 32                                                       # recurrent units of GRU / LSTM
EPOCHS = 25                                                       # training epochs (fixed, no early stopping)
BATCH = 64                                                        # mini-batch size
LR = 3e-3                                                         # Adam learning rate
CLIP = 5.0                                                        # gradient-norm clipping
DATE_COLS = ["day", "month", "year"]                              # raw date parts (z-scored per ticker later)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU if available (this baseline runs sequentially)

pd.set_option("display.width", 250)                               # print full tables, no truncation
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")

# ----------------------------------------------------------------------------- data
X_train_mxm = pd.read_csv('X_train_mxm.csv')                      # min-max scaled train features (used by DT / RF)
X_test_mxm = pd.read_csv('X_test_mxm.csv')                        # min-max scaled test features
X_train_std = pd.read_csv('X_train_std.csv')                      # z-scored train features (LR / SVM / GRU / LSTM)
X_test_std = pd.read_csv('X_test_std.csv')                        # z-scored test features
y_train = pd.read_csv('y_train.csv').iloc[:, 0].astype(int)       # train labels as an integer vector
y_test = pd.read_csv('y_test.csv').iloc[:, 0].astype(int)         # test labels as an integer vector

assert len(X_train_std) == len(X_train_mxm) == len(y_train)       # files must line up row by row (train)
assert len(X_test_std) == len(X_test_mxm) == len(y_test)          # files must line up row by row (test)
assert (X_train_std['Ticker'].values == X_train_mxm['Ticker'].values).all()  # std and mxm rows belong to the same tickers
assert (X_test_std['Ticker'].values == X_test_mxm['Ticker'].values).all()  # same check for the test files
FEATURES = [c for c in X_train_std.columns if c != 'Ticker']      # all 25 candidates + day, month, year ('Ticker' = group key)
assert FEATURES == [c for c in X_train_mxm.columns if c != 'Ticker']  # std and mxm files have the same columns


# ----------------------------------------------------------------------------- PyTorch GRU / LSTM
def set_seed(seed):                                               # seed python, numpy and torch (reproducibility)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():                                 # GPU runs: seed the GPU as well
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True                 # deterministic GPU kernels
        torch.backends.cudnn.benchmark = False                    # no autotuning (keeps runs reproducible)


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


# ----------------------------------------------------------------------------- helpers
def make_model(name, seed):                                       # returns (model, feature set): trees use mxm, the rest std
    if name == "LogisticRegression":
        return LogisticRegression(C=np.inf, solver='lbfgs', max_iter=1000, random_state=seed), "std"  # logistic regression without regularisation (C = inf)
    if name == "DecisionTree":
        return DecisionTreeClassifier(criterion='gini', random_state=seed), "mxm"  # decision tree, Gini criterion, grown fully
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=10, random_state=seed), "mxm"  # random forest with 10 trees
    if name == "SVM":
        return SVC(kernel='rbf', C=1, gamma='scale', random_state=seed), "std"  # RBF-kernel SVM
    if name == "GRU":
        return TorchRNNClassifier("gru", seed=seed), "std"        # GRU (PyTorch)
    if name == "LSTM":
        return TorchRNNClassifier("lstm", seed=seed), "std"       # LSTM (PyTorch)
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


# ----------------------------------------------------------------------------- main loops
print(f"Device: {DEVICE} | torch {torch.__version__}")
print(f"Train rows: {len(y_train)} | Test rows: {len(y_test)} | Seeds: 0..{N_SEEDS - 1} | Models: {MODELS}")
print(f"Baseline = NO feature selection: all {len(FEATURES) - len(DATE_COLS)} candidate features + {DATE_COLS} "  # baseline: every feature is used
      f"(first column 'Ticker' = group key)")
print(f"Features used ({len(FEATURES)}): {FEATURES}\n")

results = []                                                      # all (seed, ticker, model) result rows
t0 = time.time()                                                  # start of the timer
for seed in range(N_SEEDS):                                       # one full pass over all tickers and models per seed
    seed_rows = []                                                # rows of this seed
    for ticker, tr_std in X_train_std.groupby('Ticker'):          # one separate model per ticker
        te_std = X_test_std[X_test_std['Ticker'] == ticker]       # this ticker's test rows
        tr_mxm = X_train_mxm.loc[tr_std.index]                    # same train rows from the min-max file
        te_mxm = X_test_mxm.loc[te_std.index]                     # same test rows from the min-max file
        ytr = y_train.loc[tr_std.index].values                    # labels of exactly these train rows
        yte = y_test.loc[te_std.index].values                     # labels of exactly these test rows

        tr_s, te_s = tr_std[FEATURES].copy(), te_std[FEATURES].copy()  # work on copies of the z-scored frames
        mu, sd = tr_s[DATE_COLS].mean(), tr_s[DATE_COLS].std(ddof=0).replace(0, 1.0)  # train-only mean / std of the date parts (std 0 -> 1)
        tr_s[DATE_COLS] = (tr_s[DATE_COLS] - mu) / sd             # z-score day / month / year (they are raw in the files)
        te_s[DATE_COLS] = (te_s[DATE_COLS] - mu) / sd             # test uses the TRAIN statistics (no leakage)
        data = {"std_tr": tr_s.values, "std_te": te_s.values,     # arrays of this ticker: std for LR/SVM/GRU/LSTM, mxm for DT/RF
                "mxm_tr": tr_mxm[FEATURES].values, "mxm_te": te_mxm[FEATURES].values}

        if seed == 0:                                             # print the ticker sizes once
            print(f"ticker {ticker}: train {len(ytr)} (pos {ytr.sum()}) | test {len(yte)} (pos {yte.sum()})"
                  + ("  <- no positives in test: precision/recall/F1 skipped" if yte.sum() == 0 else ""))

        for name in MODELS:                                       # train and test every model
            model, fs = make_model(name, seed)                    # model + the feature set it uses
            model.fit(data[f"{fs}_tr"], ytr)                      # train on this ticker's train rows
            pred = model.predict(data[f"{fs}_te"])                # predict this ticker's test rows
            r = evaluate(yte, pred)                               # test metrics of this ticker
            row = {"model": name, "seed": seed, "ticker": ticker, "n_test": len(yte),  # one result row
                   "n_pos_test": int(yte.sum()), "n_pred_pos": int(pred.sum()), **r}
            seed_rows.append(row)                                 # collect the row
    if seed == 0:                                                 # print the banner once
        print("\n" + "#" * 110)
        print(f"BASELINE: all features (no feature selection) evaluated on the test data with {N_SEEDS} random seeds (0..{N_SEEDS - 1}) | models {MODELS}")
        print("#" * 110)
    seed_rows.sort(key=lambda r: (MODELS.index(r["model"]), r["ticker"]))  # tidy order: model, then ticker
    results += seed_rows                                          # collect the rows of all seeds
    if VERBOSE_EVAL:                                              # optional per-(seed, ticker, model) lines
        for r in seed_rows:
            print(f"  seed {seed:2d} | ticker {r['ticker']} | {r['model']:18s} | pos {r['n_pos_test']:3d} | "
                  f"pred_pos {r['n_pred_pos']:3d} | acc {fmt(r['accuracy'])} | prec {fmt(r['precision'])} "
                  f"| rec {fmt(r['recall'])} | f1 {fmt(r['f1'])}")

    avg = pd.DataFrame(seed_rows).groupby("model")[METRICS].mean().reindex(MODELS)  # per-seed result = mean over the tickers (NaN skipped)
    print(f"\n--- seed {seed}: average over tickers | elapsed {time.time() - t0:.0f}s ---")
    print(avg.to_string(), flush=True)


# ----------------------------------------------------------------------------- final report
print("\n\n" + "#" * 110)
print("FINAL REPORT")
print("#" * 110)

runs = pd.DataFrame(results)                                      # all test rows (seed x ticker x model)

per_seed = runs.groupby(["model", "seed"])[METRICS].mean().reset_index()  # mean over tickers for every (model, seed)
per_seed["model"] = pd.Categorical(per_seed["model"], MODELS, ordered=True)  # keep the model order
per_seed = per_seed.sort_values(["model", "seed"])
print("\n" + "=" * 110)
print("RESULTS PER SEED (each value = average over tickers; precision/recall/F1 skip no-positive tickers)")
print("=" * 110)
print(per_seed.to_string(index=False))

g = per_seed.groupby("model", observed=True)[METRICS]             # group the per-seed results by model
mean_df, std_df = g.mean(), g.std(ddof=1)                         # mean and sample std over the 30 seeds
print("\n" + "=" * 110)
print(f"OVERALL SUMMARY: mean and std over {N_SEEDS} seeds (no feature selection: all features)")
print("=" * 110)
print("\nMean:\n" + mean_df.to_string())
print("\nStd:\n" + std_df.to_string())
print("\nMean ± Std:")
print(pd.DataFrame({m: [f"{mean_df.loc[k, m]:.4f} ± {std_df.loc[k, m]:.4f}" for k in mean_df.index]
                    for m in METRICS}, index=mean_df.index).to_string())
print(f"\nTotal time: {time.time() - t0:.0f}s")
