"""Federated training: FedAvg, FedProx, FedAdam (FedOpt), SCAFFOLD and the proposed
trust-screened adaptive aggregation (paper Sec. 3, Algorithms 1-2).
"""
from __future__ import annotations

import copy
import io
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score)

from .ledger import PoALedger, sha256
from .model import CNNLSTM, bce_loss, get_flat, predict_proba, set_flat


@dataclass
class FLConfig:
    method: str = "proposed"  # fedavg | fedprox | fedadam | scaffold | proposed | central
    rounds: int = 30
    local_epochs: int = 1
    batch_size: int = 1024
    lr: float = 1e-3
    hidden: int = 64
    # proposed / fedprox
    alpha: float = 0.01        # proximal coefficient (Eq. 2/5); FedProx mu
    beta: float = 0.5          # softmax temperature on normalised improvement (Eq. 4)
    gamma: float = 0.0         # optional LR adaptation (old Eq. 12); disabled: it hurt on validation
    adaptive: bool = True      # use improvement-based weights
    screen: bool = True        # validator update screening + trust
    ledger: bool = True        # record on PoA ledger
    peer_eval: bool = True     # improvement measured by all institutions on their own validation folds (median)
    use_cos: bool = False      # optional cosine-to-median test (off: it rejected honest non-IID clients)
    peer_tol: float = 0.05     # absolute tolerance of the peer-improvement test
    cos_min: float = 0.0
    norm_max: float = 3.0
    tau_min: float = 0.35
    # fedadam
    server_lr: float = 0.03
    scaffold_lr: float = 0.3
    # simulation
    dropout: float = 0.0       # fraction of clients unavailable each round
    malicious: list = field(default_factory=list)
    attack: str = "none"       # none | labelflip | signflip
    n_validators: int = 3
    tol: float = 0.0           # Eq. 11 relative tolerance (0 disables early stop)
    seed: int = 0
    verbose: bool = False


def metrics_from_scores(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    mse = float(np.mean((p - y) ** 2))
    return dict(acc=(tp + tn) / len(y), prec=prec, rec=rec, f1=f1_score(y, yhat, zero_division=0),
                auc=roc_auc_score(y, p), prauc=average_precision_score(y, p), mse=mse, rmse=mse ** 0.5,
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), tpr=rec, fpr=fp / max(fp + tn, 1),
                fnr=fn / max(fn + tp, 1), tnr=tn / max(fp + tn, 1), thr=float(thr))


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f[:-1])) if len(th) else 0
    return float(th[i]) if len(th) else 0.5


def _local_train(model, X, y, cfg: FLConfig, lr, global_flat=None, mu=0.0, c=None, ck=None, rng=None):
    model.train()
    use_sgd = c is not None
    opt = torch.optim.SGD(model.parameters(), lr=lr) if use_sgd else torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    n = len(X); steps = 0
    params = list(model.parameters())
    if global_flat is not None:
        g_params, i = [], 0
        for p in params:
            g_params.append(global_flat[i:i + p.numel()].view_as(p)); i += p.numel()
    if c is not None:
        c_p, ck_p, i = [], [], 0
        for p in params:
            c_p.append(c[i:i + p.numel()].view_as(p)); ck_p.append(ck[i:i + p.numel()].view_as(p)); i += p.numel()
    for _ in range(cfg.local_epochs):
        perm = rng.permutation(n)
        for b in range(0, n, cfg.batch_size):
            idx = perm[b:b + cfg.batch_size]
            xb = torch.from_numpy(X[idx]); yb = torch.from_numpy(y[idx]).float()
            loss = lossf(model(xb), yb)
            if mu > 0 and global_flat is not None:  # proximal term (alpha/2)||w - W_t||^2
                loss = loss + 0.5 * mu * sum(((p - g) ** 2).sum() for p, g in zip(params, g_params))
            opt.zero_grad(); loss.backward()
            if c is not None:
                for p, cc, cck in zip(params, c_p, ck_p):
                    p.grad.add_(cc - cck)
            opt.step(); steps += 1
    return steps


def _bytes(t: torch.Tensor) -> bytes:
    return t.numpy().astype(np.float32).tobytes()


def run_federated(ds, cfg: FLConfig, record_curve: bool = True):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_num_threads(1)
    K = len(ds.clients)
    d = ds.X_test.shape[1]
    gmodel = CNNLSTM(d, hidden=cfg.hidden)
    W = get_flat(gmodel).clone()
    P = W.numel()
    work = CNNLSTM(d, hidden=cfg.hidden)
    n_k = np.array([c.n_raw for c in ds.clients], dtype=float)
    lr_k = np.full(K, cfg.lr)
    ledger = PoALedger(K, cfg.n_validators) if (cfg.ledger or cfg.screen) else None
    # attack data
    clients = []
    for k, c in enumerate(ds.clients):
        ytr = c.y_train
        if k in cfg.malicious and cfg.attack == "labelflip":
            ytr = 1 - ytr
        clients.append((c.X_train, ytr, c.X_val, c.y_val))
    # FedAdam state
    m_s = torch.zeros(P); v_s = torch.zeros(P) + 1e-6
    # SCAFFOLD state
    c_glob = torch.zeros(P); c_loc = [torch.zeros(P) for _ in range(K)]
    curve, round_times, train_times, ledger_times, weights_hist, rejected_hist = [], [], [], [], [], []
    prev_loss = None
    for t in range(cfg.rounds):
        t_round = time.perf_counter()
        avail = [k for k in range(K) if rng.random() >= cfg.dropout]
        if not avail:
            avail = [int(rng.integers(K))]
        if cfg.method == "proposed" and cfg.screen and ledger is not None and t >= 3:
            avail = [k for k in avail if ledger.trust(k) >= cfg.tau_min] or avail
        parent_hash = sha256(_bytes(W))
        updates, deltas, lossdrop = {}, {}, {}
        t_train = 0.0
        for k in avail:
            Xtr, ytr, Xv, yv = clients[k]
            set_flat(work, W)
            l_before = bce_loss(work, Xv, yv)
            t0 = time.perf_counter()
            mu = cfg.alpha if cfg.method in ("fedprox", "proposed") else 0.0
            if cfg.method == "scaffold":
                steps = _local_train(work, Xtr, ytr, cfg, cfg.scaffold_lr, W, 0.0, c_glob, c_loc[k], rng)
                Wk = get_flat(work).clone()
                c_new = c_loc[k] - c_glob + (W - Wk) / (steps * cfg.scaffold_lr)
                c_delta = c_new - c_loc[k]
                c_loc[k] = c_new
                updates[k] = (Wk, c_delta)
            else:
                _local_train(work, Xtr, ytr, cfg, lr_k[k] if cfg.method == "proposed" else cfg.lr, W, mu, rng=rng)
                Wk = get_flat(work).clone()
                updates[k] = Wk
            t_train = max(t_train, time.perf_counter() - t0)  # clients train in parallel
            l_after = bce_loss(work, Xv, yv)
            deltas[k] = (l_before - l_after) / max(l_before, 1e-8)  # relative improvement
            lossdrop[k] = l_after
            if k in cfg.malicious and cfg.attack == "signflip":
                updates[k] = W - 5.0 * (Wk - W)
            if k in cfg.malicious and cfg.attack != "none":
                deltas[k] = 1.0  # attacker also inflates its self-reported improvement
        # -------- aggregation --------
        t_led0 = time.perf_counter()
        keys = list(updates.keys())
        if cfg.method == "scaffold":
            Ws = torch.stack([updates[k][0] for k in keys])
        else:
            Ws = torch.stack([updates[k] for k in keys])
        U = Ws - W
        screen_ok = {k: True for k in keys}
        if cfg.method == "proposed" and cfg.peer_eval and len(keys) >= 3:
            # every available institution evaluates every candidate on its own validation fold;
            # Delta_k = median over evaluators (incl. k itself) of the relative loss reduction.
            base = {}
            for j in keys:
                set_flat(work, W); base[j] = bce_loss(work, clients[j][2], clients[j][3])
            peer = {k: [] for k in keys}
            for jj, k in enumerate(keys):
                set_flat(work, Ws[jj])
                for j in keys:
                    if j in cfg.malicious and cfg.attack != "none":  # colluding evaluators lie
                        r = 1.0 if k in cfg.malicious else -1.0
                    elif j == k:
                        r = deltas[k] if not (k in cfg.malicious and cfg.attack != "none") else 1.0
                    else:
                        lj = bce_loss(work, clients[j][2], clients[j][3])
                        r = (base[j] - lj) / max(base[j], 1e-8)
                    peer[k].append(r)
            for k in keys:
                deltas[k] = float(np.median(peer[k]))
        if cfg.method == "proposed" and cfg.screen and len(keys) >= 3:
            norms = U.norm(dim=1); mnorm = norms.median()
            dl = np.array([deltas[k] for k in keys]); md = np.median(dl)
            band = max(3 * 1.4826 * np.median(np.abs(dl - md)), cfg.peer_tol)
            if cfg.use_cos:
                med = U.median(dim=0).values
                cos = (U @ med) / (norms * med.norm() + 1e-12)
            for j, k in enumerate(keys):
                ok = bool(norms[j] <= cfg.norm_max * mnorm)
                if cfg.peer_eval:
                    ok = ok and bool(deltas[k] >= md - band)
                if cfg.use_cos:
                    ok = ok and bool(cos[j] >= cfg.cos_min)
                screen_ok[k] = ok
        accepted = set(keys)
        if ledger is not None and cfg.method == "proposed":
            txs = [ledger.client_submit(k, t, _bytes(Ws[j]), parent_hash, deltas[k]) for j, k in enumerate(keys)]
            accepted, records = ledger.validate_round(t, txs, parent_hash, screen_ok if cfg.screen else {})
            if not accepted:
                accepted = set(keys)
        rejected_hist.append(sorted(set(keys) - accepted))
        idx = [j for j, k in enumerate(keys) if k in accepted]
        acc_keys = [keys[j] for j in idx]
        nk = torch.tensor(n_k[acc_keys])
        if cfg.method == "proposed" and cfg.adaptive:
            dl = np.array([deltas[k] for k in acc_keys])
            medd = np.median(dl); mad = np.median(np.abs(dl - medd)) * 1.4826 + 1e-8
            z = np.clip((dl - medd) / mad, -3, 3)
            tau = np.array([ledger.trust(k) if (ledger is not None and cfg.screen) else 1.0 for k in acc_keys])
            logits = np.log(n_k[acc_keys] / n_k[acc_keys].sum()) + np.log(tau) + cfg.beta * z
            lam = np.exp(logits - logits.max()); lam = lam / lam.sum()
            for k, zz in zip(acc_keys, z):  # Eq. 12 learning-rate adaptation
                lr_k[k] = cfg.lr * (1 + cfg.gamma * float(np.clip(zz / 3, -1, 1)))
        elif cfg.method == "proposed":
            tau = np.array([ledger.trust(k) if (ledger is not None and cfg.screen) else 1.0 for k in acc_keys])
            lam = n_k[acc_keys] * tau; lam = lam / lam.sum()
        else:
            lam = (nk / nk.sum()).numpy()
        lam_t = torch.tensor(lam, dtype=torch.float32)
        if cfg.method == "fedadam":
            g = (lam_t[:, None] * U[idx]).sum(0)  # pseudo-gradient (negative)
            m_s = 0.9 * m_s + 0.1 * g
            v_s = 0.99 * v_s + 0.01 * g * g
            W = W + cfg.server_lr * m_s / (v_s.sqrt() + 1e-3)
        elif cfg.method == "scaffold":
            W = (lam_t[:, None] * Ws[idx]).sum(0)
            c_glob = c_glob + torch.stack([updates[k][1] for k in acc_keys]).mean(0) * (len(acc_keys) / K)
        else:
            W = (lam_t[:, None] * Ws[idx]).sum(0)
        weights_hist.append({int(k): float(l) for k, l in zip(acc_keys, lam)})
        if ledger is not None and cfg.method == "proposed":
            ledger.append_block(t, records, _bytes(W))
        t_led = time.perf_counter() - t_led0
        # -------- monitoring (Eq. 10/11, federated) --------
        set_flat(gmodel, W)
        Rdiv = float(((Ws - W) ** 2).sum(1).mean())
        gl = float(sum(n_k[k] * bce_loss(gmodel, clients[k][2], clients[k][3]) for k in range(K)) / n_k.sum())
        if record_curve and ((t + 1) % 5 == 0 or t == 0):
            pt = predict_proba(gmodel, ds.X_test)
            curve.append(dict(round=t + 1, val_loss=gl, R=Rdiv, test_auc=float(roc_auc_score(ds.y_test, pt)),
                              test_loss=float(np.mean(-(ds.y_test * np.log(pt + 1e-7) + (1 - ds.y_test) * np.log(1 - pt + 1e-7))))))
        round_times.append(time.perf_counter() - t_round); train_times.append(t_train); ledger_times.append(t_led)
        if cfg.verbose:
            print(f"[{cfg.method}] round {t+1} val_loss={gl:.4f} rej={rejected_hist[-1]} lam={np.round(lam,3)}")
        if cfg.tol > 0 and prev_loss is not None and abs(gl - prev_loss) / prev_loss < cfg.tol:
            break
        prev_loss = gl
    # -------- final evaluation --------
    set_flat(gmodel, W)
    pv = np.concatenate([predict_proba(gmodel, c.X_val) for c in ds.clients])
    yv = np.concatenate([c.y_val for c in ds.clients])
    thr = best_threshold(yv, pv)
    pt = predict_proba(gmodel, ds.X_test)
    res = metrics_from_scores(ds.y_test, pt, thr)
    res["rounds_run"] = len(round_times)
    res["mean_round_s"] = float(np.mean(round_times))
    res["mean_train_s"] = float(np.mean(train_times))
    res["mean_ledger_s"] = float(np.mean(ledger_times))
    out = dict(metrics=res, curve=curve, weights=weights_hist, rejected=rejected_hist)
    if ledger is not None and cfg.method == "proposed":
        out["ledger"] = dict(timing=ledger.timing, stats=ledger.stats, blocks=len(ledger.chain),
                             chain_valid=ledger.verify_chain(), size_bytes=ledger.size_bytes(),
                             trust=[ledger.trust(k) for k in range(K)])
        out["_ledger_obj"] = ledger
    out["_model"] = gmodel
    return out


def run_central(ds, cfg: FLConfig):
    """Centralised CNN-LSTM trained on the pooled training data (upper reference, not private)."""
    torch.manual_seed(cfg.seed); rng = np.random.default_rng(cfg.seed)
    model = CNNLSTM(ds.X_test.shape[1], hidden=cfg.hidden)
    c2 = copy.copy(cfg); c2.local_epochs = 1
    for _ in range(max(1, cfg.rounds // 3)):  # equal-ish compute budget to FL
        _local_train(model, ds.X_train_central, ds.y_train_central, c2, cfg.lr, rng=rng)
    pv = predict_proba(model, ds.X_val); thr = best_threshold(ds.y_val, pv)
    res = metrics_from_scores(ds.y_test, predict_proba(model, ds.X_test), thr)
    return dict(metrics=res, _model=model)
