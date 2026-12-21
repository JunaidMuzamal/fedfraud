"""Dataset loading, leakage-safe preprocessing and non-IID federated partitioning.

Preprocessing order (identical for every dataset, see paper Sec. 4.2):
  1. Load raw table, drop identifiers, label-encode categorical columns
     (encoders are fit on the training split only; unseen categories -> -1).
  2. Stratified split into train / validation / test BEFORE any resampling.
  3. Partition the training split across K clients with a Dirichlet(alpha)
     label/quantity skew (non-IID).  Each client additionally keeps 10% of its
     own partition as a local validation fold (used for the improvement term).
  4. Federated standardisation: every client reports (n, sum, sum of squares)
     of its training partition; the server combines them into global mean/std.
     No raw record leaves a client.
  5. SMOTE is applied ONLY to each client's local training fold, after steps
     2-4.  Validation and test data are never resampled and keep the natural
     fraud prevalence.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class ClientData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    n_raw: int  # local training samples before SMOTE (used for n_k)


@dataclass
class FederatedDataset:
    name: str
    feature_names: list
    clients: list
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_train_central: np.ndarray
    y_train_central: np.ndarray
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Raw loaders
# ----------------------------------------------------------------------------

def load_creditcard(data_dir: str):
    """ULB Credit Card Fraud (Dal Pozzolo et al.). 284,807 rows, 492 frauds."""
    path = os.path.join(data_dir, "creditcard.csv")
    df = pd.read_csv(path)
    y = df.pop("Class").to_numpy().astype(np.int64)
    # 'Time' is seconds since the first transaction; convert to hour-of-day.
    df["Hour"] = (df["Time"] // 3600) % 24
    df = df.drop(columns=["Time"])
    df["Amount"] = np.log1p(df["Amount"])  # log-amount, a monotone transform
    return df, y, []


def load_paysim(data_dir: str, max_rows: int | None = None, seed: int = 0):
    """PaySim mobile-money log (Lopez-Rojas et al., 2016)."""
    cands = [f for f in os.listdir(data_dir) if f.lower().startswith(("ps_2017", "paysim"))]
    if not cands:
        raise FileNotFoundError("PaySim CSV not found in " + data_dir)
    df = pd.read_csv(os.path.join(data_dir, cands[0]))
    if max_rows and len(df) > max_rows:
        # keep every fraud, subsample legitimate transactions uniformly
        fr = df[df.isFraud == 1]
        lg = df[df.isFraud == 0].sample(max_rows - len(fr), random_state=seed)
        df = pd.concat([fr, lg]).sample(frac=1.0, random_state=seed)
    y = df.pop("isFraud").to_numpy().astype(np.int64)
    df = df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"], errors="ignore")
    df["hour"] = df["step"] % 24
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    for c in ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        df[c] = np.log1p(df[c].clip(lower=0))
    return df, y, ["type"]


def load_ieee(data_dir: str, max_rows: int | None = None, seed: int = 0, max_features: int = 60):
    """IEEE-CIS (Vesta) train_transaction.csv (+ train_identity.csv if present)."""
    tr = pd.read_csv(os.path.join(data_dir, "train_transaction.csv"))
    idp = os.path.join(data_dir, "train_identity.csv")
    if os.path.exists(idp):
        tr = tr.merge(pd.read_csv(idp), on="TransactionID", how="left")
    if max_rows and len(tr) > max_rows:
        fr = tr[tr.isFraud == 1]
        lg = tr[tr.isFraud == 0].sample(max_rows - len(fr), random_state=seed)
        tr = pd.concat([fr, lg]).sample(frac=1.0, random_state=seed)
    y = tr.pop("isFraud").to_numpy().astype(np.int64)
    tr = tr.drop(columns=["TransactionID"])
    tr["hour"] = (tr["TransactionDT"] // 3600) % 24
    tr = tr.drop(columns=["TransactionDT"])
    tr["TransactionAmt"] = np.log1p(tr["TransactionAmt"])
    # keep the semantic columns plus the least-missing engineered columns
    keep = ["TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain", "hour",
            "DeviceType", "addr1", "dist1", "C1", "C2", "C13", "C14", "D1", "D10", "D15"]
    keep = [c for c in keep if c in tr.columns]
    rest = tr.drop(columns=keep).isna().mean().sort_values().index.tolist()
    num_rest = [c for c in rest if tr[c].dtype != object][: max(0, max_features - len(keep))]
    tr = tr[keep + num_rest]
    cats = [c for c in tr.columns if tr[c].dtype == object]
    return tr, y, cats


SYN_FEATURES = ["TransactionAmount", "DeviceType", "TransactionInterval", "AccountAge",
                "TransactionFrequency", "LocationMatch", "HourOfDay", "MerchantRisk",
                "AmountToAvgRatio", "FailedLogins", "CardPresent", "InternationalTx"]


def make_synthetic(n: int = 200_000, fraud_rate: float = 0.02, seed: int = 0):
    """Synthetic federated transaction generator (documented, fully reproducible).

    Semantic features mirror attributes that appear in IEEE-CIS / PaySim style data.
    The fraud score is a known non-linear function of the features plus noise, so
    the 'true' drivers are known and SHAP rankings can be sanity-checked.
    Client heterogeneity is introduced later by the Dirichlet partitioner and by a
    per-client covariate shift (see `apply_client_shift`).
    """
    rng = np.random.default_rng(seed)
    amt = rng.lognormal(3.5, 1.1, n)
    device = rng.choice(4, n, p=[0.55, 0.3, 0.1, 0.05])  # 0 desktop,1 mobile,2 tablet,3 unknown
    interval = rng.exponential(3600, n)  # seconds since previous tx
    age = rng.gamma(2.0, 400, n)  # account age in days
    freq = rng.poisson(5, n)  # tx in last 24h
    locm = rng.binomial(1, 0.9, n)
    hour = rng.integers(0, 24, n)
    mrisk = rng.beta(2, 8, n)
    ratio = rng.lognormal(0, 0.5, n)
    failed = rng.poisson(0.2, n)
    cardp = rng.binomial(1, 0.6, n)
    intl = rng.binomial(1, 0.08, n)
    z = (0.9 * (np.log1p(amt) - 3.5) + 0.8 * (device == 3) + 0.4 * (device == 1)
         - 0.6 * np.log1p(interval / 60) / 3 - 0.7 * np.log1p(age) / 7 + 0.12 * freq
         - 0.9 * locm + 0.4 * ((hour < 5) | (hour > 22)) + 1.5 * mrisk + 0.6 * np.log(ratio)
         + 0.5 * failed - 0.3 * cardp + 0.5 * intl + rng.normal(0, 0.6, n))
    thr = np.quantile(z, 1 - fraud_rate)
    y = (z > thr).astype(np.int64)
    df = pd.DataFrame(dict(zip(SYN_FEATURES, [np.log1p(amt), device, np.log1p(interval), np.log1p(age), freq,
                                              locm, hour, mrisk, np.log(ratio), failed, cardp, intl])))
    return df, y, []


# ----------------------------------------------------------------------------
# Federated preparation
# ----------------------------------------------------------------------------

def dirichlet_partition(y: np.ndarray, K: int, alpha: float, rng: np.random.Generator, min_size: int = 200):
    """Label-skewed Dirichlet partition (Hsu et al., 2019). Returns list of index arrays."""
    for _ in range(100):
        parts = [[] for _ in range(K)]
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        sizes = [len(p) for p in parts]
        pos = [int(y[p].sum()) for p in parts]
        if min(sizes) >= min_size and min(pos) >= 5:
            return [np.array(p) for p in parts]
    raise RuntimeError("Could not find a valid Dirichlet partition")


def _encode(df: pd.DataFrame, cats: list, train_idx: np.ndarray):
    df = df.copy()
    for c in cats:
        vals = df[c].astype(str)
        uniq = {v: i for i, v in enumerate(sorted(vals.iloc[train_idx].unique()))}
        df[c] = vals.map(uniq).fillna(-1).astype(float)
    df = df.astype(float)
    med = df.iloc[train_idx].median()
    return df.fillna(med).to_numpy(dtype=np.float32)


def prepare(name: str, data_dir: str, K: int = 5, alpha: float = 0.5, seed: int = 0,
            smote: bool = True, smote_ratio: float = 0.1, max_rows: int | None = None,
            split=(0.7, 0.1, 0.2), shift: bool = False) -> FederatedDataset:
    from imblearn.over_sampling import SMOTE

    rng = np.random.default_rng(seed)
    if name == "creditcard":
        df, y, cats = load_creditcard(data_dir)
    elif name == "paysim":
        df, y, cats = load_paysim(data_dir, max_rows=max_rows, seed=seed)
    elif name == "ieee":
        df, y, cats = load_ieee(data_dir, max_rows=max_rows, seed=seed)
    elif name == "synthetic":
        df, y, cats = make_synthetic(n=max_rows or 200_000, seed=1234)  # fixed data, seed varies split
    else:
        raise ValueError(name)
    feats = list(df.columns)
    idx = np.arange(len(y))
    tr_frac, va_frac, te_frac = split
    tr_idx, tmp = train_test_split(idx, train_size=tr_frac, stratify=y, random_state=seed)
    va_idx, te_idx = train_test_split(tmp, test_size=te_frac / (va_frac + te_frac), stratify=y[tmp],
                                      random_state=seed)
    X = _encode(df, cats, tr_idx)

    parts = dirichlet_partition(y[tr_idx], K, alpha, rng)
    # federated standardisation from client sufficient statistics
    n_tot, s1, s2 = 0, np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for p in parts:
        xp = X[tr_idx[p]].astype(np.float64)
        n_tot += len(xp); s1 += xp.sum(0); s2 += (xp ** 2).sum(0)
    mu = s1 / n_tot
    sd = np.sqrt(np.maximum(s2 / n_tot - mu ** 2, 1e-12))
    Xs = ((X - mu) / sd).astype(np.float32)
    Xs = np.clip(Xs, -10, 10)

    clients = []
    for k, p in enumerate(parts):
        gi = tr_idx[p]
        Xk, yk = Xs[gi], y[gi]
        if shift:  # per-client covariate shift for the synthetic stress test
            Xk = Xk + rng.normal(0, 0.15, size=(1, Xk.shape[1])).astype(np.float32)
        Xtr, Xv, ytr, yv = train_test_split(Xk, yk, test_size=0.1, stratify=yk, random_state=seed + k)
        n_raw = len(ytr)
        cur = ytr.sum() / max(len(ytr) - ytr.sum(), 1)  # minority:majority ratio
        if smote and ytr.sum() >= 6 and cur < smote_ratio:
            Xtr, ytr = SMOTE(sampling_strategy=smote_ratio, k_neighbors=5, random_state=seed + k).fit_resample(Xtr, ytr)
        clients.append(ClientData(Xtr.astype(np.float32), ytr.astype(np.int64), Xv, yv, n_raw))

    # centralised baseline sees the union of client training folds (with SMOTE applied globally once)
    Xc = Xs[tr_idx]; yc = y[tr_idx]
    if smote and yc.sum() / max(len(yc) - yc.sum(), 1) < smote_ratio:
        Xc, yc = SMOTE(sampling_strategy=smote_ratio, random_state=seed).fit_resample(Xc, yc)
    info = dict(n_total=int(len(y)), n_fraud=int(y.sum()), n_features=int(X.shape[1]),
                client_sizes=[int(c.n_raw) for c in clients],
                client_fraud=[int(np.sum(c.y_val) + 0) for c in clients],
                client_fraud_rate=[float(y[tr_idx[p]].mean()) for p in parts],
                n_train=int(len(tr_idx)), n_val=int(len(va_idx)), n_test=int(len(te_idx)))
    return FederatedDataset(name, feats, clients, Xs[va_idx], y[va_idx], Xs[te_idx], y[te_idx],
                            Xc.astype(np.float32), yc.astype(np.int64), info)
