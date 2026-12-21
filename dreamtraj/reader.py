"""The Reader: a small flow-matching transformer that turns the 13 context tokens read from the video
model into 13 pose tokens [du, dv, s, r6d], all relative to the first frame:

    du, dv : shift of the object's bearing (x/z, y/z) from its bearing in the first frame
    s      : log(z / z0), depth relative to the first frame
    r6d    : first two columns of R0^T R_t, rotation relative to the first frame
"""
import glob
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import settings as S

TOKEN_DIM = 9
IDENTITY_TOKEN = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)     # the first frame is the reference


def timestep_embedding(t, dim):
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float().unsqueeze(-1) * freq.unsqueeze(0)
    return torch.cat([torch.cos(a), torch.sin(a)], -1)


def sincos(n, dim, device=None):
    pos = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    out = torch.zeros(n, dim, device=device)
    out[:, 0::2] = torch.sin(pos * freq)
    out[:, 1::2] = torch.cos(pos * freq)
    return out


class PoseEmbed(nn.Module):
    def __init__(self, d, in_dim, length):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.register_buffer("pos", sincos(length, d), persistent=False)

    def forward(self, x):
        return self.mlp(x) + self.pos[:x.shape[1]].unsqueeze(0)


class AdaLNZero(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, 3 * d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)

    def forward(self, x, c):
        scale, shift, gate = self.proj(c).chunk(3, -1)
        return self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)


class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4.0):
        super().__init__()
        self.a1, self.a2, self.a3 = AdaLNZero(d), AdaLNZero(d), AdaLNZero(d)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp_ratio)), nn.GELU(), nn.Linear(int(d * mlp_ratio), d))

    def forward(self, x, c, ctx):
        h, g = self.a1(x, c)
        x = x + g * self.sa(h, h, h, need_weights=False)[0]
        h, g = self.a2(x, c)
        x = x + g * self.ca(h, ctx, ctx, need_weights=False)[0]
        h, g = self.a3(x, c)
        return x + g * self.mlp(h)


class Reader(nn.Module):
    """Pose tokens attend to the context tokens; the flow time, the pooled context and the extra
    conditions (instruction embedding, domain flag) enter through AdaLN-Zero."""

    def __init__(self, d_in, d=256, heads=8, blocks=4, length=13, cond_dims=None):
        super().__init__()
        self.length = length
        self.cond = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.register_buffer("ctx_pos", sincos(length, d), persistent=False)
        self.pose = PoseEmbed(d, TOKEN_DIM, length)
        self.tau = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.ec = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(v), nn.Linear(v, d)) for k, v in (cond_dims or {}).items()})
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(blocks)])
        self.fn = nn.LayerNorm(d)
        self.head = nn.Linear(d, TOKEN_DIM)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def context(self, feat):
        ctx = self.cond(feat) + self.ctx_pos.unsqueeze(0)
        return ctx, ctx.mean(1)

    def forward(self, x, tau, ctx, pooled, cond=None):
        h = self.pose(x)
        c = pooled + self.tau(timestep_embedding(tau, pooled.shape[-1]))
        for name, value in (cond or {}).items():
            c = c + self.ec[name](value)
        for blk in self.blocks:
            h = blk(h, c, ctx)
        return self.head(self.fn(h))


@torch.no_grad()
def sample(model, feat, cond=None, steps=S.READER_STEPS):
    """Euler integration of the learned velocity from Gaussian noise; the first token stays the identity."""
    B = feat.shape[0]
    anchor = torch.tensor(IDENTITY_TOKEN, device=feat.device)
    ctx, pooled = model.context(feat)
    x = torch.randn(B, model.length, TOKEN_DIM, device=feat.device)
    x[:, 0] = anchor
    for i in range(steps):
        tau = torch.full((B,), i / steps, device=feat.device)
        x = x + model(x, tau, ctx, pooled, cond) * (1.0 / steps)
        x[:, 0] = anchor
    return x


def r6d_to_matrix(r6):
    """[..., 6] -> [..., 3, 3] by Gram-Schmidt; the 6-D vector holds the first two columns."""
    a1, a2 = r6[..., :3], r6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], dim=-1)


# ---------------------------------------------------------------------- checkpoints
def save_checkpoint(path, model, mean, std, proj):
    """One fold = Reader weights + the PCA (mean, std, projection) fitted on that fold's training features."""
    from safetensors.torch import save_file
    tensors = {f"model.{k}": v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    for name, value in (("pca.mean", mean), ("pca.std", std), ("pca.proj", proj)):
        tensors[name] = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
    cond = {k: int(m[0].normalized_shape[0]) for k, m in model.ec.items()}
    meta = {"d_in": str(model.cond[0].normalized_shape[0]), "length": str(model.length),
            "cond": ",".join(f"{k}:{v}" for k, v in cond.items())}
    save_file(tensors, path, metadata=meta)


def load_checkpoint(path, device="cpu"):
    from safetensors import safe_open
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    cond = dict((k, int(v)) for k, v in (c.split(":") for c in meta["cond"].split(",") if c))
    model = Reader(int(meta["d_in"]), length=int(meta["length"]), cond_dims=cond)
    model.load_state_dict({k[6:]: v for k, v in tensors.items() if k.startswith("model.")})
    return dict(model=model.to(device).eval(), mean=tensors["pca.mean"].numpy(), std=tensors["pca.std"].numpy(),
                proj=tensors["pca.proj"].numpy())


def load_readers(directory, device="cpu", fold=None):
    """All fold checkpoints of a directory (or a single one)."""
    files = sorted(glob.glob(os.path.join(directory, "reader_fold*.safetensors")))
    if fold is not None:
        files = [f for f in files if os.path.basename(f) == f"reader_fold{int(fold)}.safetensors"]
    if not files:
        raise FileNotFoundError(f"no reader_fold*.safetensors in {directory}" + ("" if fold is None else f" for fold {fold}"))
    return [load_checkpoint(f, device) for f in files]


@torch.no_grad()
def predict(readers, context, geometry, text, domain=1, draws=1, seed=0):
    """Median over the given checkpoints and `draws` sampler draws each -> pose tokens [13, 9].

    context [13, 15360], geometry [13, 4], text [768] (instruction embedding); domain 1 = generated video."""
    device = next(readers[0]["model"].parameters()).device
    if seed is not None:
        torch.manual_seed(int(seed))
    out = []
    for r in readers:
        x = ((np.asarray(context, np.float32) - r["mean"]) / r["std"]) @ r["proj"]
        feat = torch.tensor(np.concatenate([x, np.asarray(geometry, np.float32)], 1)).unsqueeze(0).to(device)
        feat = feat.expand(draws, -1, -1).contiguous()
        cond = {}
        if "domain" in r["model"].ec:
            cond["domain"] = torch.tensor(np.eye(2, dtype=np.float32)[int(domain)]).unsqueeze(0).to(device).expand(draws, -1).contiguous()
        if "text" in r["model"].ec:
            cond["text"] = torch.tensor(np.asarray(text, np.float32)).unsqueeze(0).to(device).expand(draws, -1).contiguous()
        out.append(sample(r["model"], feat, cond).cpu().numpy())
    return np.median(np.concatenate(out), 0)


# ---------------------------------------------------------------------- tokens <-> poses
def tokens_to_trajectory(tokens, anchor):
    """Pose tokens + anchor -> metric trajectory in the camera frame of the input image.

    anchor: dict with u0, v0 (bearing of the object in the first frame, i.e. (pixel - c) / f), z0 (its
    depth in metres) and the intrinsics fx, fy, cx, cy.
    Returns positions [13, 3] (metres), rotations [13, 3, 3] (R0^T R_t) and the projected pixel path [13, 2]."""
    tok = np.asarray(tokens, np.float64)
    z = anchor["z0"] * np.exp(tok[:, 2])
    u, v = anchor["u0"] + tok[:, 0], anchor["v0"] + tok[:, 1]
    xyz = np.stack([u * z, v * z, z], 1)
    rot = r6d_to_matrix(torch.tensor(tok[:, 3:9])).numpy()
    pix = np.stack([anchor["cx"] + anchor["fx"] * u, anchor["cy"] + anchor["fy"] * v], 1)
    return xyz, rot, pix


def poses_to_tokens(poses):
    """Object-to-camera transforms [13, 4, 4] (camera frame of the first frame) -> pose tokens [13, 9] and the
    anchor (u0, v0, z0).  Returns (None, None) if the object is not in front of the camera in every frame."""
    P = np.asarray(poses, np.float64)
    z = P[:, 2, 3]
    if (z <= 1e-3).any():
        return None, None
    u, v = P[:, 0, 3] / z, P[:, 1, 3] / z
    rel = np.einsum("ij,tjk->tik", P[0, :3, :3].T, P[:, :3, :3])
    r6d = np.concatenate([rel[:, :, 0], rel[:, :, 1]], 1)
    tokens = np.concatenate([np.stack([u - u[0], v - v[0], np.log(z / z[0])], 1), r6d], 1).astype(np.float32)
    return tokens, np.array([u[0], v[0], z[0]])
