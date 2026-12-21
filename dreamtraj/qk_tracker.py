"""Query-key attention as an implicit point tracker: soft-match reference-frame query patches against
every patch of every latent frame."""
import torch
import torch.nn.functional as F


def qk_to_grid(x, grid):
    """[B, seq, heads, d] -> [B, F, H, W, heads, d] for a (F, H, W) patch grid."""
    B, _, n, d = x.shape
    Fr, H, W = grid
    return x[:, :Fr * H * W].reshape(B, Fr, H, W, n, d)


@torch.no_grad()
def tracks_allheads(q, k, grid, query_hw, ref_frame=0, temp=0.05, eps=1e-6):
    """Per-head tracks of the query patches, always matched from the reference frame.

    q, k: [B, seq, heads, d] (RoPE applied).  query_hw: [N, 2] (row, col) patch coordinates on the reference frame.
    Returns [B, F, N, heads, 2] (row, col) patch coordinates (soft-argmax)."""
    device = q.device
    Fr, H, W = grid
    qg = qk_to_grid(q, grid).float()
    kg = qk_to_grid(k, grid).float()
    B, _, _, _, n, d = qg.shape
    N = query_hw.shape[0]
    kgf = F.normalize(kg.reshape(B, Fr, H * W, n, d), dim=-1, eps=eps)
    ii, jj = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    coords = torch.stack([ii.flatten(), jj.flatten()], -1).float()
    qh = query_hw[:, 0].round().long().clamp(0, H - 1)
    qw = query_hw[:, 1].round().long().clamp(0, W - 1)
    tracks = torch.zeros(B, Fr, N, n, 2, device=device)
    tracks[:, ref_frame] = query_hw.float().to(device)[None, :, None, :].expand(B, N, n, 2).clone()
    qq = F.normalize(qg[:, ref_frame, qh, qw], dim=-1, eps=eps)
    for t in range(Fr):
        if t == ref_frame:
            continue
        sim = torch.einsum("bvnd,bmnd->bvnm", qq, kgf[:, t])
        w = torch.softmax(sim / temp, dim=-1)
        tracks[:, t] = torch.einsum("bvnm,mc->bvnc", w, coords)
    return tracks


def patch_to_pixel(tracks_hw, vae_stride=(4, 8, 8), patch=(1, 2, 2)):
    """Patch (row, col) -> model-input pixel (y, x) at cell centres."""
    sh, sw = vae_stride[1] * patch[1], vae_stride[2] * patch[2]
    out = torch.empty_like(tracks_hw, dtype=torch.float32)
    out[..., 0] = (tracks_hw[..., 0].float() + 0.5) * sh
    out[..., 1] = (tracks_hw[..., 1].float() + 0.5) * sw
    return out
