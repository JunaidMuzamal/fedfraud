"""Run every experiment reported in the revised manuscript.

usage: python run_experiments.py --data-dir data --out results --datasets creditcard synthetic [--workers 4]
Each job writes results/<group>/<dataset>__<tag>__s<seed>.json and is skipped if it exists.
"""
import argparse
import os as _os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SEEDS = [0, 1, 2, 3, 4]
ROUNDS = int(os.environ.get("FL_ROUNDS", 20))


def jobs_for(dataset):
    J = []
    # 1) main comparison, 5 seeds
    for s in SEEDS:
        for m in ["central", "fedavg", "fedprox", "fedadam", "scaffold", "proposed"]:
            J.append(("main", dataset, m, dict(method=m), s))
    # 2) ablation, 3 seeds (base = fedavg, full = proposed from main)
    for s in SEEDS[:3]:
        J.append(("ablation", dataset, "adaptive_self", dict(method="proposed", peer_eval=False, screen=False, ledger=False), s))
        if s == 0:  # identical to adaptive_self by construction (ledger without screening never rejects); checked once
            J.append(("ablation", dataset, "adaptive_ledger", dict(method="proposed", peer_eval=False, screen=False, ledger=True), s))
        J.append(("ablation", dataset, "adaptive_peer", dict(method="proposed", peer_eval=True, screen=False, ledger=True), s))
        J.append(("ablation", dataset, "screen_only", dict(method="proposed", adaptive=False, screen=True), s))
        J.append(("ablation", dataset, "full_lr_adapt", dict(method="proposed", gamma=0.5), s))
    if dataset != "creditcard":
        return J
    # 3) adversarial clients (client 1 and 3 malicious = 40% of clients, correctly signed)
    for s in SEEDS[:3]:
        for atk in ["labelflip", "signflip"]:
            for tag, kw in [("fedavg", dict(method="fedavg")),
                            ("adaptive_noscreen", dict(method="proposed", peer_eval=False, screen=False, ledger=True)),
                            ("proposed", dict(method="proposed"))]:
                J.append(("attack", dataset, f"{atk}_{tag}", dict(kw, malicious=[1, 3], attack=atk), s))
    # 4) client dropout
    for s in SEEDS[:3]:
        for dr in [0.2, 0.4]:
            for tag, m in [("fedavg", "fedavg"), ("proposed", "proposed")]:
                J.append(("dropout", dataset, f"{tag}_d{int(dr*100)}", dict(method=m, dropout=dr), s))
    return J


def run_job(args):
    group, dataset, tag, kw, seed, data_dir, out, max_rows = args
    path = os.path.join(out, group, f"{dataset}__{tag}__s{seed}.json")
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from fedfraud.data import prepare
    from fedfraud.fl import FLConfig, run_central, run_federated
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    ds = prepare(dataset, data_dir, K=5, alpha=0.5, seed=seed, shift=(dataset == "synthetic"),
                 max_rows=max_rows.get(dataset))
    cfg = FLConfig(rounds=ROUNDS, seed=seed, **kw)
    if kw["method"] == "central":
        torch.set_num_threads(1)
    r = run_central(ds, cfg) if kw["method"] == "central" else run_federated(ds, cfg)
    r = {k: v for k, v in r.items() if not k.startswith("_")}
    r["config"] = {k: (v if not isinstance(v, set) else list(v)) for k, v in cfg.__dict__.items()}
    r["dataset_info"] = ds.info
    r["wall_s"] = time.time() - t0
    with open(path, "w") as f:
        json.dump(r, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"done {path} {r['wall_s']:.0f}s f1={r['metrics']['f1']:.3f} auc={r['metrics']['auc']:.3f}", flush=True)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="+", default=["creditcard", "synthetic"])
    ap.add_argument("--groups", nargs="+", default=["main", "ablation", "attack", "dropout"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    max_rows = {"paysim": 200_000, "ieee": 300_000, "synthetic": 200_000}
    J = []
    for d in a.datasets:
        J += [j + (a.data_dir, a.out, max_rows) for j in jobs_for(d) if j[0] in a.groups]
    # main first so the headline tables finish early
    order = {"main": 0, "ablation": 1, "attack": 2, "dropout": 3}
    J.sort(key=lambda j: (order[j[0]], j[4]))
    print(f"{len(J)} jobs", flush=True)
    with Pool(a.workers) as p:
        for _ in p.imap_unordered(run_job, J):
            pass
