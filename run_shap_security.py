"""SHAP explainability, ledger security tests and membership-inference check.

usage: python run_shap_security.py --data-dir data --out results --datasets creditcard paysim synthetic

For each dataset (seed 0) it trains the proposed model, then
  * computes local SHAP values at every client on its OWN data in the dataset's
    native feature space (PermutationExplainer, 100 background rows, 300 explained rows),
  * aggregates normalised importances only across clients that share that feature space
    (sample-size weighted, Eq. 15 of the revision) and reports cross-client rank stability,
  * checks that SHAP is post-hoc: model predictions are bit-identical before/after,
  * runs ledger tamper / replay / forged-signature tests,
  * runs a loss-threshold membership-inference attack (Yeom et al., 2018) on the global model.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def shap_for(model, X_bg, X_ex, names):
    import shap
    import torch
    from fedfraud.model import predict_proba

    f = lambda x: predict_proba(model, x.astype(np.float32))
    expl = shap.explainers.Permutation(f, shap.maskers.Independent(X_bg, max_samples=len(X_bg)))
    sv = expl(X_ex, max_evals=2 * X_ex.shape[1] + 1, silent=True).values
    return sv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="+", default=["creditcard", "paysim", "synthetic"])
    ap.add_argument("--rounds", type=int, default=20)
    a = ap.parse_args()
    import torch
    from scipy.stats import kendalltau
    from sklearn.metrics import roc_auc_score
    from fedfraud.data import prepare
    from fedfraud.fl import FLConfig, run_federated
    from fedfraud.ledger import PoALedger, sha256
    from fedfraud.model import predict_proba
    torch.set_num_threads(4)
    os.makedirs(os.path.join(a.out, "shap"), exist_ok=True)
    max_rows = {"paysim": 200_000, "synthetic": 200_000, "ieee": 300_000}
    for dsn in a.datasets:
        path = os.path.join(a.out, "shap", f"{dsn}.json")
        if os.path.exists(path):
            continue
        ds = prepare(dsn, a.data_dir, K=5, alpha=0.5, seed=0, shift=(dsn == "synthetic"), max_rows=max_rows.get(dsn))
        r = run_federated(ds, FLConfig(method="proposed", rounds=a.rounds, seed=0), record_curve=False)
        model = r["_model"]
        rng = np.random.default_rng(0)
        p_before = predict_proba(model, ds.X_test)
        # ---- local SHAP per client ----
        local_I, n_k, t_shap = [], [], []
        for k, c in enumerate(ds.clients):
            Xl = c.X_val  # client's own held-out data (natural prevalence)
            pos = np.where(c.y_val == 1)[0]; neg = np.where(c.y_val == 0)[0]
            ex = np.concatenate([pos[:100], rng.choice(neg, min(200, len(neg)), replace=False)])
            bg = Xl[rng.choice(len(Xl), min(100, len(Xl)), replace=False)]
            t0 = time.time()
            sv = shap_for(model, bg, Xl[ex], ds.feature_names)
            t_shap.append(time.time() - t0)
            imp = np.abs(sv).mean(0)
            local_I.append((imp / imp.sum()).tolist())
            n_k.append(c.n_raw)
        I = np.array(local_I); w = np.array(n_k, float) / sum(n_k)
        glob = (w[:, None] * I).sum(0)
        order = np.argsort(-glob)
        taus = []
        for i in range(len(I)):
            for j in range(i + 1, len(I)):
                taus.append(kendalltau(I[i], I[j]).statistic)
        # ---- case example: highest-scored true fraud in test set ----
        pt = p_before
        fr = np.where(ds.y_test == 1)[0]
        ci = int(fr[np.argmax(pt[fr])])
        bg = ds.clients[0].X_val[rng.choice(len(ds.clients[0].X_val), 100, replace=False)]
        case_sv = shap_for(model, bg, ds.X_test[ci:ci + 1], ds.feature_names)[0]
        p_after = predict_proba(model, ds.X_test)
        # ---- membership inference (loss threshold) ----
        Xm = np.concatenate([c.X_train[: c.n_raw] for c in ds.clients])  # original (non-SMOTE) rows come first
        ym = np.concatenate([c.y_train[: c.n_raw] for c in ds.clients])
        sel = rng.choice(len(Xm), min(20000, len(Xm)), replace=False)
        Xm, ym = Xm[sel], ym[sel]
        selt = rng.choice(len(ds.X_test), min(20000, len(ds.X_test)), replace=False)
        Xn, yn = ds.X_test[selt], ds.y_test[selt]
        pm = predict_proba(model, Xm); pn = predict_proba(model, Xn)
        lm = -(ym * np.log(pm + 1e-7) + (1 - ym) * np.log(1 - pm + 1e-7))
        ln = -(yn * np.log(pn + 1e-7) + (1 - yn) * np.log(1 - pn + 1e-7))
        mia_auc = roc_auc_score(np.r_[np.ones(len(lm)), np.zeros(len(ln))], -np.r_[lm, ln])
        # fraud-only MIA (minority records are the most exposed)
        fm, fn_ = lm[ym == 1], ln[yn == 1]
        mia_fraud = roc_auc_score(np.r_[np.ones(len(fm)), np.zeros(len(fn_))], -np.r_[fm, fn_]) if len(fm) and len(fn_) else None
        out = dict(dataset=dsn, features=ds.feature_names, local_importance=local_I, client_n=n_k,
                   global_importance=glob.tolist(), ranking=[ds.feature_names[i] for i in order],
                   kendall_tau_mean=float(np.mean(taus)), kendall_tau_min=float(np.min(taus)),
                   shap_seconds_per_client=float(np.mean(t_shap)),
                   case=dict(index=ci, score=float(pt[ci]), shap=case_sv.tolist(), x=ds.X_test[ci].tolist()),
                   posthoc_identical=bool(np.array_equal(p_before, p_after)),
                   mia_auc=float(mia_auc), mia_auc_fraud=mia_fraud, metrics=r["metrics"])
        # ---- ledger security tests (once) ----
        if dsn == a.datasets[0]:
            L = PoALedger(5, 3)
            upd = os.urandom(4096); parent = sha256(b"W0")
            tx = L.client_submit(0, 0, upd, parent, 0.1)
            ok1, _ = L.validate_round(0, [tx], parent, {})
            tx2 = L.client_submit(1, 0, upd, parent, 0.1)
            tx2["payload"] = tx2["payload"].replace(b"0.1", b"0.9")  # tampered after signing
            ok2, _ = L.validate_round(0, [tx2], parent, {})
            ok3, _ = L.validate_round(1, [tx], sha256(b"W1"), {})  # replay of round-0 update in round 1
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            forger = Ed25519PrivateKey.generate()
            tx4 = L.client_submit(2, 0, upd, parent, 0.1)
            tx4["sig"] = forger.sign(tx4["payload"])  # signed with an unregistered key
            ok4, recs = L.validate_round(0, [tx4], parent, {})
            tx5 = L.client_submit(3, 0, os.urandom(4096), parent, 0.1)
            ok5, recs5 = L.validate_round(0, [tx5], parent, {3: False})  # correctly signed, fails screening
            L.append_block(0, recs + recs5, b"W1")
            chain_ok = L.verify_chain()
            L.chain[-1].records[0]["accepted"] = True  # retroactive tampering of a stored record
            chain_tampered_detected = not L.verify_chain()
            out["ledger_tests"] = dict(valid_accepted=0 in ok1, tampered_rejected=1 not in ok2,
                                       replay_rejected=0 not in ok3, forged_rejected=2 not in ok4,
                                       signed_but_screened_rejected=3 not in ok5, chain_valid=chain_ok,
                                       retro_tamper_detected=chain_tampered_detected)
        with open(path, "w") as f:
            json.dump(out, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print("done", dsn, out["ranking"][:6], "tau", out["kendall_tau_mean"], "mia", mia_auc, flush=True)


if __name__ == "__main__":
    main()
