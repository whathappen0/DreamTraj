"""Hooks on a Wan DiT: run the model's own forward, capture hidden states and the RoPE-applied
self-attention q/k at chosen blocks, and stop after the deepest block that is needed."""
import glob
import os
import sys
import types
from contextlib import contextmanager

import torch


class _StopForward(Exception):
    """Raised inside a block forward hook to skip the remaining blocks."""


def _capturing_self_attn_forward(self, x, seq_lens, grid_sizes, freqs):
    # Same computation as WanSelfAttention.forward, additionally storing q and k after RoPE.
    mod = sys.modules[self.__class__.__module__]
    rope_apply, flash_attention = mod.rope_apply, mod.flash_attention
    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    q = self.norm_q(self.q(x)).view(b, s, n, d)
    k = self.norm_k(self.k(x)).view(b, s, n, d)
    v = self.v(x).view(b, s, n, d)
    store = self._hook_store
    to = (lambda t: t.detach().cpu()) if store["_cpu"] else (lambda t: t.detach())
    q_rope = rope_apply(q, grid_sizes, freqs)
    k_rope = rope_apply(k, grid_sizes, freqs)
    store["q"], store["k"] = to(q_rope), to(k_rope)
    x = flash_attention(q=q_rope, k=k_rope, v=v, k_lens=seq_lens, window_size=self.window_size)
    return self.o(x.flatten(2))


class HookedWanModel:
    """Wraps a WanModel instance; never changes its weights."""

    def __init__(self, model):
        self.model = model

    @contextmanager
    def _capture_qk(self, layers, move_to_cpu):
        stores, originals = {}, {}
        try:
            for l in sorted(set(int(x) for x in layers)):
                attn = self.model.blocks[l].self_attn
                attn._hook_store = stores[l] = {"_cpu": bool(move_to_cpu)}
                originals[l] = attn.forward
                attn.forward = types.MethodType(_capturing_self_attn_forward, attn)
            yield stores
        finally:
            for l, fwd in originals.items():
                attn = self.model.blocks[l].self_attn
                attn.forward = fwd
                del attn._hook_store

    @contextmanager
    def _capture_hidden(self, hidden_layers, stop_layer, out, move_to_cpu):
        keep = set(int(l) for l in hidden_layers)
        stop = None if stop_layer is None else int(stop_layer)
        handles = []

        def make(idx):
            def hook(_m, _i, o):
                if idx in keep:
                    out[idx] = o.detach().cpu() if move_to_cpu else o.detach()
                if stop is not None and idx == stop:
                    raise _StopForward
            return hook

        try:
            for i in keep | ({stop} if stop is not None else set()):
                handles.append(self.model.blocks[i].register_forward_hook(make(i)))
            yield
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def extract(self, forward_kwargs, stop_layer=None, hidden_layers=(), qk_layers=(), move_to_cpu=False):
        """Returns {'hidden': {layer: [B, seq, dim]}, 'qk': {layer: {'q', 'k'}}} with q/k of shape [B, seq, heads, d]."""
        hidden, qk = {}, {}
        with self._capture_qk(qk_layers, move_to_cpu) as stores, \
                self._capture_hidden(hidden_layers, stop_layer, hidden, move_to_cpu):
            try:
                self.model(**forward_kwargs)
            except _StopForward:
                pass
        for l, s in stores.items():
            qk[l] = {"q": s["q"], "k": s["k"]}
        return {"hidden": hidden, "qk": qk}


def use_wan_code(wan_code):
    """Make `algorithms.wan.modules` and `algorithms.wan.utils` of a Large Video Planner checkout importable.

    Only these two sub-packages are needed.  They are registered under bare parent packages so that the
    checkout's top-level __init__ files (which import its training stack) are not executed."""
    root = os.path.join(wan_code, "algorithms", "wan")
    if not os.path.isfile(os.path.join(root, "modules", "model.py")):
        raise FileNotFoundError(f"{wan_code} does not contain algorithms/wan/modules (see README, 'Wan model code')")
    for name, path in (("algorithms", os.path.dirname(root)), ("algorithms.wan", root)):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [path]
            sys.modules[name] = pkg


def load_wan22_expert(ckpt_dir, device="cuda", dtype=torch.bfloat16):
    """Load one Wan2.2-I2V-A14B expert (high_noise_model or low_noise_model).

    Wan2.2 I2V injects the image only through the channel-concatenated condition, so its weights fit a
    text-conditioned WanModel with in_dim=36.  Call use_wan_code() first."""
    from safetensors.torch import load_file
    from algorithms.wan.modules.model import WanModel
    import torch.nn.init as init

    # Every parameter is overwritten below, so skip the (slow) random initialisation.
    names = ("kaiming_uniform_", "kaiming_normal_", "xavier_uniform_", "xavier_normal_", "uniform_", "normal_", "trunc_normal_")
    saved = {n: getattr(init, n) for n in names if hasattr(init, n)}
    for n in saved:
        setattr(init, n, lambda t, *a, **k: t)
    try:
        model = WanModel(model_type="t2v", patch_size=(1, 2, 2), text_len=512, in_dim=36, dim=5120, ffn_dim=13824,
                         freq_dim=256, out_dim=16, num_heads=40, num_layers=40, qk_norm=True, cross_attn_norm=True, eps=1e-6)
    finally:
        for n, f in saved.items():
            setattr(init, n, f)
    model = model.eval().requires_grad_(False).to(dtype)
    target = dict(model.named_parameters())
    target.update(dict(model.named_buffers()))
    missing = set(target)
    for shard in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        part = load_file(shard)
        for k, v in part.items():
            if k in target:
                target[k].data.copy_(v.to(dtype))
                missing.discard(k)
        del part
    if missing:
        raise RuntimeError(f"{ckpt_dir}: {len(missing)} parameters not found in the checkpoint, e.g. {sorted(missing)[:3]}")
    return model.to(device)
