"""From hooked activations to the Reader's input: 13 context tokens of
[pooled hidden states of three blocks (3 x 5120) | 4 geometry channels of the attention track]."""
import numpy as np
import torch

from . import settings as S
from .qk_tracker import patch_to_pixel, tracks_allheads


def _half_precision(device):
    """The Reader's training features were extracted with the attention matching running under bfloat16
    autocast; the same precision is used here so that the features agree with them exactly."""
    return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))


@torch.no_grad()
def attention_tracks(q, k, grid, query_hw, device):
    """Track every query point through the 13 latent frames with every head of the tracking block.
    Returns a float32 tensor [frames, points, heads, 2], (y, x) in model pixels."""
    with _half_precision(device):
        tr = tracks_allheads(q.float().to(device), k.float().to(device), grid, query_hw.to(device),
                             temp=S.TRACK_TEMPERATURE, ref_frame=0)
        return patch_to_pixel(tr)[0]


def geometry_channels(tracks, head=S.TRACK_HEAD):
    """Point tracks -> [frames, 4]: centroid shift (x, y; fractions of the frame), log-spread ratio
    (a relative-depth cue) and in-plane rotation of the point cloud (in units of 90 degrees)."""
    cen = tracks.mean(1)                                                   # [F, heads, 2]
    spread = np.linalg.norm(tracks - cen[:, None], axis=3).mean(1)         # [F, heads]
    p0 = tracks[0] - tracks[0].mean(0)
    pc = tracks - tracks.mean(1, keepdims=True)
    m = np.einsum("fphi,phj->fhij", pc, p0)
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    rot = np.degrees(np.arctan2(r[..., 1, 0], r[..., 0, 0]))               # [F, heads]
    return _channels(cen[:, head], spread[:, head], rot[:, head])


@torch.no_grad()
def geometry_channels_recorded(tracks, head=S.TRACK_HEAD):
    """Same channels for the recorded-video domain, whose training features were computed on the GPU with the
    closed-form in-plane rotation.  tracks: tensor [frames, points, heads, 2]."""
    with _half_precision(tracks.device):
        cen = tracks.mean(1)
        spread = (tracks - cen[:, None]).norm(dim=3).mean(1)
        p0 = tracks[0] - tracks[0].mean(0)
        pc = tracks - tracks.mean(1, keepdim=True)
        m = torch.einsum("fphi,phj->fhij", pc, p0)
        rot = torch.rad2deg(torch.atan2(m[..., 1, 0] - m[..., 0, 1], m[..., 0, 0] + m[..., 1, 1]))
    return _channels(*(x[:, head].float().cpu().numpy() for x in (cen, spread, rot)))


def _channels(cen, spread, rot):
    c = cen.astype(np.float64)
    sp = np.clip(spread.astype(np.float64), 1e-6, None)
    a = rot.astype(np.float64)
    g = np.stack([(c[:, 1] - c[0, 1]) / S.WIDTH, (c[:, 0] - c[0, 0]) / S.HEIGHT,
                  np.log(sp[0]) - np.log(sp), np.abs(a) / 90.0], 1)
    return np.nan_to_num(g.astype(np.float32))


@torch.no_grad()
def pooled_hidden(hidden, grid, device, cells=S.POOL_CELLS):
    """Hidden states [seq, dim] of one block -> [frames, dim]: mean inside each of cells x cells spatial
    cells, then mean over the cells (stored in half precision, as the Reader was trained)."""
    F, H, W = grid
    feat = hidden.to(device)
    g = feat[:F * H * W].reshape(F, H, W, feat.shape[-1])
    ys = np.linspace(0, H, cells + 1).astype(int)
    xs = np.linspace(0, W, cells + 1).astype(int)
    out = [g[:, ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(F, -1, g.shape[-1]).float().mean(1).cpu().numpy()
           for i in range(cells) for j in range(cells)]
    return np.stack(out).astype(np.float16).astype(np.float32).mean(0)


def reader_inputs(read, query_hw, recorded=False):
    """Output of WanBackbone.run / read_recorded -> (context [13, 15360] float16, geometry [13, 4] float32)."""
    dev = read["device"]
    tracks = attention_tracks(read["q"], read["k"], read["grid"], query_hw, dev)
    geometry = geometry_channels_recorded(tracks) if recorded else geometry_channels(tracks.cpu().numpy())
    context = np.concatenate([pooled_hidden(read["hidden"][L], read["grid"], dev) for L in S.HIDDEN_BLOCKS], 1)
    return context.astype(np.float16), geometry
