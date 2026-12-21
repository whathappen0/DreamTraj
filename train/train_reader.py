#!/usr/bin/env python3
"""Train the Reader with K-fold cross-fitting on a feature cache.

    python train/train_reader.py --data cache.npz --out runs/reader

The cache (see train/build_cache.py) is one .npz with, for N samples:
    context   [N, 13, 15360] float16   pooled hidden states read from the video model
    geometry  [N, 13, 4]     float32   channels of the attention track
    tokens    [N, 13, 9]     float32   target pose tokens [du, dv, log(z/z0), r6d]
    text      [N, 768]       float32   instruction embeddings
    domain    [N]            optional  0 = features read on recorded video, 1 = on generated video (default 1)
    anchor    [N, 3]         optional  (u0, v0, z0); only used to report errors in centimetres
    group     [N]            optional  samples with the same value share a source clip (see --group-folds)

Every fold writes reader_fold{k}.safetensors (weights + the PCA fitted on that fold's training features);
held-out predictions of all folds go to oof_predictions.npz.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dreamtraj import settings as S                                     # noqa: E402
from dreamtraj.reader import IDENTITY_TOKEN, Reader, r6d_to_matrix, sample, save_checkpoint   # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--group-folds", action="store_true", help="split by `group` so that a source clip never spans folds")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--warmup-epochs", type=int, default=40, help="first stage: generated-video samples only")
    ap.add_argument("--recorded-fraction", type=float, default=0.6, help="share of recorded-video samples per batch in the second stage")
    ap.add_argument("--gen-depth-weight", type=float, default=0.75, help="loss weight of the depth channel on generated-video samples")
    ap.add_argument("--gen-rot-weight", type=float, default=0.75, help="loss weight of the rotation channels on generated-video samples")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pca", type=int, default=S.PCA_DIM)
    ap.add_argument("--seed", type=int, help="fix it for a repeatable run (random by default)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def trajectory_loss(v, v_target, x_t, x_1, tau, w_rot, w_depth):
    """Flow-matching loss with per-sample weights on the depth and rotation channels.

    Velocity error + end-point error (0.1) + rotation geodesic of the denoised estimate (0.1) + a second-difference
    smoothness term on (du, dv, s) (0.05).  The first token is the fixed reference and is left out."""
    e2 = (v[:, 1:] - v_target[:, 1:]) ** 2
    c_uv = e2[:, :, :2].mean()
    c_dep = (e2[:, :, 2].mean(dim=1) * w_depth).mean()
    c_rot = (e2[:, :, 3:9].mean(dim=(1, 2)) * w_rot).mean()
    loss = c_uv + c_dep + c_rot
    x_hat = x_t + (1 - tau[:, None, None]) * v                              # denoised estimate
    ee = (x_hat[:, -1] - x_1[:, -1]) ** 2
    loss = loss + 0.1 * (ee[:, :2].mean() + (ee[:, 2] * w_depth).mean() + (ee[:, 3:9].mean(dim=1) * w_rot).mean())
    Rp, Rg = r6d_to_matrix(x_hat[:, 1:, 3:9]), r6d_to_matrix(x_1[:, 1:, 3:9])
    trace = (Rp.transpose(-1, -2) @ Rg).diagonal(dim1=-2, dim2=-1).sum(-1)
    loss = loss + 0.1 * ((1 - (trace - 1) / 2).clamp(0, 2).mean(dim=1) * w_rot).mean()
    d = x_hat[:, 1:, :3]
    if d.shape[1] >= 3:
        loss = loss + 0.05 * ((d[:, 2:] - 2 * d[:, 1:-1] + d[:, :-2]) ** 2).mean()
    return loss, (c_uv.item(), c_dep.item(), c_rot.item())


def make_folds(n, k, rng, group=None):
    if group is None:
        order = rng.permutation(n)
        return [order[i::k].tolist() for i in range(k)]
    groups = rng.permutation(np.unique(group))
    fold_of = {g: i % k for i, g in enumerate(groups)}
    folds = [[] for _ in range(k)]
    for i in rng.permutation(n):
        folds[fold_of[group[i]]].append(int(i))
    return folds


def fit_pca(X, train, rng, dim):
    """Standardise and project the 15360-d context features; fitted on a row subsample of the training folds."""
    rows = np.concatenate([X[i].astype(np.float32) for i in train[:600]])
    sub = rows[rng.choice(len(rows), min(8000, len(rows)), replace=False)]
    mean, std = sub.mean(0), sub.std(0) + 1e-6
    _, _, vt = np.linalg.svd((sub - mean) / std, full_matrices=False)
    return mean, std, vt[:dim].T.astype(np.float32)


def metrics(pred, target, anchor):
    """Per-sample errors, reported as the median over samples as in the paper: position (cm) and rotation (deg),
    each averaged over the frames and at the last frame."""
    out = {}
    Rp, Rg = r6d_to_matrix(torch.tensor(pred[:, :, 3:9])), r6d_to_matrix(torch.tensor(target[:, :, 3:9]))
    trace = (Rp.transpose(-1, -2) @ Rg).diagonal(dim1=-2, dim2=-1).sum(-1)
    deg = torch.rad2deg(torch.arccos(((trace - 1) / 2).clamp(-1, 1))).numpy()
    out["rotation_deg"], out["final_rotation_deg"] = float(np.median(deg.mean(1))), float(np.median(deg[:, -1]))
    if anchor is not None and np.isfinite(anchor).all():
        def xyz(tok):
            z = anchor[:, None, 2] * np.exp(tok[:, :, 2])
            return np.stack([(tok[:, :, 0] + anchor[:, None, 0]) * z, (tok[:, :, 1] + anchor[:, None, 1]) * z, z], -1)
        err = np.linalg.norm(xyz(pred) - xyz(target), axis=-1) * 100
        out["position_cm"], out["final_position_cm"] = float(np.median(err.mean(1))), float(np.median(err[:, -1]))
    return out


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    rng = np.random.default_rng(a.seed)
    if a.seed is not None:
        torch.manual_seed(a.seed)
    z = np.load(a.data)
    X, G, Y, T = z["context"], z["geometry"].astype(np.float32), z["tokens"].astype(np.float32), z["text"].astype(np.float32)
    dom = z["domain"].astype(int) if "domain" in z.files else np.ones(len(Y), int)
    anchor = z["anchor"].astype(np.float64) if "anchor" in z.files else None
    group = z["group"] if "group" in z.files else None
    # Degenerate targets (object passing through the camera plane) would dominate the loss.
    keep = (np.abs(Y[:, :, :2]).max(axis=(1, 2)) <= 1.5) & (np.abs(Y[:, :, 2]).max(axis=1) <= 2.0)
    if not keep.all():
        print(f"[data] dropped {(~keep).sum()} samples with degenerate targets")
        X, G, Y, T, dom = X[keep], G[keep], Y[keep], T[keep], dom[keep]
        anchor = anchor[keep] if anchor is not None else None
        group = group[keep] if group is not None else None
    n, L = len(Y), Y.shape[1]
    print(f"[data] {n} samples: {(dom == 0).sum()} recorded-video, {(dom == 1).sum()} generated-video", flush=True)
    folds = make_folds(n, a.folds, rng, group if a.group_folds else None)
    cond_dims = {"domain": 2, "text": T.shape[1]}
    identity = torch.tensor(IDENTITY_TOKEN, device=dev)
    oof = np.zeros_like(Y)
    log = open(os.path.join(a.out, "log.jsonl"), "w")

    for fi, val in enumerate(folds):
        train = np.setdiff1d(np.arange(n), val)
        mean, std, proj = fit_pca(X, train, rng, a.pca)

        def prep(idx):
            x = ((X[idx].astype(np.float32) - mean) / std) @ proj
            return np.concatenate([x, G[idx]], -1).astype(np.float32)

        def cond_of(idx):
            return {"domain": torch.tensor(np.eye(2, dtype=np.float32)[dom[idx]]).to(dev), "text": torch.tensor(T[idx]).to(dev)}

        Xtr, Ytr, Ctr = torch.tensor(prep(train)).to(dev), torch.tensor(Y[train]).to(dev), cond_of(train)
        w_rot = torch.tensor(np.where(dom[train] == 1, a.gen_rot_weight, 1.0).astype(np.float32)).to(dev)
        w_dep = torch.tensor(np.where(dom[train] == 1, a.gen_depth_weight, 1.0).astype(np.float32)).to(dev)
        model = Reader(Xtr.shape[-1], length=L, cond_dims=cond_dims).to(dev)
        opt = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.95), weight_decay=0.01)

        # 10% of the training folds are set aside to monitor the loss (no early stopping).
        n_mon = max(32, len(train) // 10)
        mon, fit = np.arange(len(train))[:n_mon], np.arange(len(train))[n_mon:]
        fit_gen = torch.tensor(np.array([j for j in fit if dom[train[j]] == 1], int), device=dev)
        fit_rec = torch.tensor(np.array([j for j in fit if dom[train[j]] == 0], int), device=dev)
        steps_per_epoch = max(1, -(-len(fit) // a.batch))
        warmup, total = a.warmup_epochs * steps_per_epoch, a.epochs * steps_per_epoch

        def step_loss(ii):
            x1 = Ytr[ii].clone()
            x0 = torch.randn_like(x1)
            x0[:, 0], x1[:, 0] = identity, identity
            tau = torch.rand(len(ii), device=dev)
            xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * x1
            ctx, pooled = model.context(Xtr[ii])
            v = model(xt, tau, ctx, pooled, {k: c[ii] for k, c in Ctr.items()})
            return trajectory_loss(v, x1 - x0, xt, x1, tau, w_rot[ii], w_dep[ii])

        for step in range(total):
            model.train()
            if step < warmup and len(fit_gen) >= a.batch:                    # stage 1: generated-video samples only
                ii = fit_gen[torch.randperm(len(fit_gen), device=dev)[:a.batch]]
            else:                                                            # stage 2: fixed mix of the two domains
                n_rec = min(len(fit_rec), int(round(a.batch * a.recorded_fraction))) if len(fit_gen) else a.batch
                n_gen = a.batch - n_rec
                parts = []
                if n_rec and len(fit_rec):
                    parts.append(fit_rec[torch.randint(len(fit_rec), (n_rec,), device=dev)])
                if n_gen and len(fit_gen):
                    parts.append(fit_gen[torch.randint(len(fit_gen), (n_gen,), device=dev)])
                ii = torch.cat(parts)
            loss, parts_ = step_loss(ii)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 0:
                rec = dict(fold=fi, step=step, stage=1 if step < warmup else 2, train=loss.item(), uv=parts_[0], depth=parts_[1], rot=parts_[2])
                if step >= warmup:
                    model.eval()
                    with torch.no_grad():
                        rec["monitor"] = step_loss(torch.tensor(mon, device=dev))[0].item()
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step % 1000 == 0:
                    print(f"  fold {fi} step {step}/{total} loss {loss.item():.4f}", flush=True)

        model.eval()
        Xva, Cva = torch.tensor(prep(np.array(val))).to(dev), cond_of(np.array(val))
        oof[val] = sample(model, Xva, Cva).cpu().numpy()
        save_checkpoint(os.path.join(a.out, f"reader_fold{fi}.safetensors"), model, mean, std, proj)
        m = metrics(oof[val], Y[val], anchor[val] if anchor is not None else None)
        print(f"fold {fi}: {len(train)} train / {len(val)} held out  " + "  ".join(f"{k} {v:.2f}" for k, v in m.items()), flush=True)

    fold_of = np.zeros(n, int)
    for fi, val in enumerate(folds):
        fold_of[val] = fi
    np.savez(os.path.join(a.out, "oof_predictions.npz"), tokens=oof, target=Y, fold=fold_of, domain=dom)
    report = {name: metrics(oof[dom == d], Y[dom == d], anchor[dom == d] if anchor is not None else None)
              for d, name in ((0, "recorded"), (1, "generated")) if (dom == d).any()}
    json.dump(report, open(os.path.join(a.out, "oof_metrics.json"), "w"), indent=1)
    print("held-out:", json.dumps(report))


if __name__ == "__main__":
    main()
