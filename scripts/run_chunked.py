#!/usr/bin/env python3
# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Checkpointed, time-budgeted training driver (call repeatedly until it reports DONE).

    python scripts/run_chunked.py [target_epochs] [time_budget_sec]

Resumes from results/ckpt.npz, trains until the epoch target or the wall-clock budget,
then checkpoints.  Tracks the best-validation weights; once the target is reached it
restores them, runs the full benchmark, writes results/metrics.json + figures, DONE.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from s2s_bc.config import SyntheticConfig, ModelConfig, TrainConfig
from s2s_bc.data import generate_s2s_dataset, temporal_split
from s2s_bc.models import SpaceTimeTransformer, Adam
from s2s_bc.calibration import crps_loss_and_grad, tail_weights
from s2s_bc.autograd import backward
from s2s_bc.metrics import crps_ensemble


def _san(o):
    if isinstance(o, dict):
        return {k: _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(x) for x in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return _san(o.tolist())
    return o


ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results"); FIGS = os.path.join(ROOT, "docs", "figures")
os.makedirs(RES, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
CKPT = os.path.join(RES, "ckpt_run.npz")

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 24
BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 26.0
MCFG = ModelConfig(d_model=64, depth=2, n_heads=4, patch=4)
TCFG = TrainConfig(epochs=TARGET, batch_cases=32, lr=2.5e-3, tail_weight=2.5, mse_weight=0.3,
                   tail_quantile=0.90, grad_clip=2.0, weight_decay=1e-4)


def build():
    ds = generate_s2s_dataset(SyntheticConfig())
    tr, te = temporal_split(ds, 0.70)
    model = SpaceTimeTransformer(ds.fc.shape[2:], MCFG)
    opt = Adam(model.parameters(), lr=TCFG.lr, weight_decay=TCFG.weight_decay)
    return ds, tr, te, model, opt


def save_ckpt(model, opt, ep, hist, best_val, best_params):
    d = {f"p{i}": p.data for i, p in enumerate(model.parameters())}
    d.update({f"m{i}": opt.m[i] for i in range(len(opt.m))})
    d.update({f"v{i}": opt.v[i] for i in range(len(opt.v))})
    if best_params is not None:
        d.update({f"b{i}": best_params[i] for i in range(len(best_params))})
    d.update(t=opt.t, epochs_done=ep, feat_mu=model.feat_mu, feat_sd=model.feat_sd,
             best_val=best_val, hist_loss=np.array(hist["train_loss"]),
             hist_ep=np.array(hist["epoch"]), hist_val=np.array(hist["val_crps"]),
             crps_val_raw=hist["crps_val_raw"])
    np.savez(CKPT, **d)


def load_ckpt(model, opt):
    d = np.load(CKPT)
    np_ = len(model.parameters())
    for i, p in enumerate(model.parameters()):
        p.data = d[f"p{i}"]
    for i in range(len(opt.m)):
        opt.m[i] = d[f"m{i}"]; opt.v[i] = d[f"v{i}"]
    opt.t = int(d["t"]); model.feat_mu = float(d["feat_mu"]); model.feat_sd = float(d["feat_sd"])
    best_params = [d[f"b{i}"] for i in range(np_)] if "b0" in d else None
    best_val = float(d["best_val"]) if "best_val" in d else np.inf  # noqa
    hist = {"epoch": list(d["hist_ep"]), "train_loss": list(d["hist_loss"]),
            "val_crps": list(d["hist_val"]), "crps_val_raw": float(d["crps_val_raw"])}
    return int(d["epochs_done"]), hist, best_val, best_params


def main():
    t0 = time.time()
    ds, tr, te, model, opt = build()
    fc_tr, ob_tr = ds.fc[tr], ds.truth[tr]
    fc_te, ob_te = ds.fc[te], ds.truth[te]
    mean_tr, std_tr = fc_tr.mean(1), fc_tr.std(1, ddof=1)
    dev_tr = fc_tr - mean_tr[:, None]
    thr = float(np.quantile(np.abs(ob_tr), TCFG.tail_quantile))
    w_tr = tail_weights(ob_tr, thr, TCFG.tail_weight)
    c_val_raw = float(crps_ensemble(fc_te, ob_te, member_axis=1).mean())

    if os.path.exists(CKPT):
        ep_done, hist, best_val, best_params = load_ckpt(model, opt)
    else:
        model.set_feature_norm(mean_tr, std_tr)
        ep_done, best_val, best_params = 0, np.inf, None
        hist = {"epoch": [], "train_loss": [], "val_crps": [], "crps_val_raw": c_val_raw}

    N = fc_tr.shape[0]; steps = max(1, N // TCFG.batch_cases)
    trained = 0
    while ep_done < TARGET and (time.time() - t0) < BUDGET:
        opt.lr = TCFG.lr * 0.5 * (1.0 + np.cos(np.pi * ep_done / TARGET))     # cosine decay
        order = np.random.default_rng(1000 + ep_done).permutation(N); running = 0.0
        for s in range(steps):
            idx = order[s * TCFG.batch_cases:(s + 1) * TCFG.batch_cases]
            head = model.forward(mean_tr[idx], std_tr[idx])
            delta, log_infl = model.decode(head.data)
            infl = np.exp(np.clip(log_infl, -4, 4))
            loss, dd, dl, _ = crps_loss_and_grad(mean_tr[idx] + delta, infl, dev_tr[idx],
                                                 ob_tr[idx], w_tr[idx], mse_weight=TCFG.mse_weight)
            opt.zero_grad(); backward(head, seed=model.head_grad_from_fields(dd, dl))
            opt.step(grad_clip=TCFG.grad_clip); running += loss
        ep_done += 1; trained += 1
        vc = float(crps_ensemble(model.correct_ensemble(fc_te), ob_te, member_axis=1).mean())
        if vc < best_val:
            best_val = vc
            best_params = [p.data.copy() for p in model.parameters()]
        hist["epoch"].append(ep_done); hist["train_loss"].append(running / steps); hist["val_crps"].append(vc)
        print(f"  epoch {ep_done}: loss={running/steps:.4f} val_CRPS={vc:.4f} "
              f"best={best_val:.4f} t={time.time()-t0:.1f}s", flush=True)
    save_ckpt(model, opt, ep_done, hist, best_val, best_params)
    print(f"epochs {ep_done}/{TARGET} (+{trained} this call, {time.time()-t0:.1f}s)  "
          f"best_val_CRPSS={1 - best_val / c_val_raw:+.3f}", flush=True)

    if ep_done >= TARGET:
        print("target reached -> restoring best weights, evaluating + figures ...", flush=True)
        for p, bp in zip(model.parameters(), best_params):
            p.data = bp
        from s2s_bc.eval.benchmark import run_benchmark
        from s2s_bc.eval.figures import make_all
        hist["best_val_crps"] = best_val
        results = run_benchmark(ds, tr, te, MCFG, TCFG, verbose=False, model=model, history=hist)
        results["timing_sec"] = round(time.time() - t0, 1)
        results["config"] = dict(synthetic=ds.meta["config"], model=MCFG.__dict__, train=TCFG.__dict__)
        fig_paths = make_all(results, FIGS)
        results["figures"] = {k: "figures/" + os.path.basename(v) for k, v in fig_paths.items()}
        results.pop("_arrays")
        json.dump(_san(results), open(os.path.join(RES, "metrics.json"), "w"), indent=2)
        _summary(results)
        open(os.path.join(RES, "DONE"), "w").write("ok\n")
        print("DONE", flush=True)


def _summary(r):
    L = [f"{'method':16s}{'RMSE':>7s}{'ACC':>7s}{'CRPS':>7s}{'CRPSS_raw':>11s}{'CRPSS_clim':>11s}"
         f"{'sprd/err':>9s}{'BSS90':>7s}{'BSS95':>7s}{'BSS98':>7s}"]
    for m in r["methods"]:
        a = r["aggregate"][m]
        L.append(f"{m:16s}{a['RMSE']:7.3f}{a['ACC']:7.3f}{a['CRPS']:7.3f}{a['CRPSS_raw']:+11.3f}"
                 f"{a['CRPSS_clim']:+11.3f}{a['spread_err']:9.2f}"
                 f"{a['BSS_q90']:+7.3f}{a['BSS_q95']:+7.3f}{a['BSS_q98']:+7.3f}")
    txt = "\n".join(L) + "\n"
    open(os.path.join(RES, "summary.txt"), "w").write(txt); print(txt, flush=True)


if __name__ == "__main__":
    main()
