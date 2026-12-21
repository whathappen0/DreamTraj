"""The frozen video model: Wan2.2-I2V-A14B, sampled up to the read step and hooked there."""
import gc
import os

import numpy as np
import torch

from . import settings as S
from .wan_hooks import HookedWanModel, load_wan22_expert, use_wan_code

VAE_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
VAE_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
           3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]


class WanBackbone:
    """Loads both experts, the VAE and the text encoder of a Wan2.2-I2V-A14B checkpoint directory.

    wan_dir must contain high_noise_model/, low_noise_model/, Wan2.1_VAE.pth,
    models_t5_umt5-xxl-enc-bf16.pth and google/umt5-xxl (the layout of the official release).
    wan_code is a checkout of Large Video Planner, whose `algorithms/wan` holds the Wan model code (see README)."""

    vae_stride = (4, 8, 8)
    patch = (1, 2, 2)

    def __init__(self, wan_dir, wan_code=None, device="cuda", high_device=None, dtype=torch.bfloat16):
        use_wan_code(wan_code)
        from algorithms.wan.modules.t5 import umt5_xxl
        from algorithms.wan.modules.tokenizers import HuggingfaceTokenizer
        from algorithms.wan.modules.vae import video_vae_factory

        self.dev = device
        self.high_dev = high_device or device
        self.dtype = dtype
        print("[wan] loading low-noise expert", flush=True)
        self.low = load_wan22_expert(os.path.join(wan_dir, "low_noise_model"), device=self.dev, dtype=dtype)
        print("[wan] loading high-noise expert", flush=True)
        self.high = load_wan22_expert(os.path.join(wan_dir, "high_noise_model"), device=self.high_dev, dtype=dtype)
        self.hooked_low, self.hooked_high = HookedWanModel(self.low), HookedWanModel(self.high)

        print("[wan] loading VAE and text encoder", flush=True)
        vae = video_vae_factory(pretrained_path=os.path.join(wan_dir, "Wan2.1_VAE.pth"), z_dim=16, device="cpu")
        self.vae = vae.eval().requires_grad_(False).to(dtype).to(self.dev)
        self.vae_scale = [torch.tensor(VAE_MEAN, dtype=dtype, device=self.dev),
                          1.0 / torch.tensor(VAE_STD, dtype=dtype, device=self.dev)]
        # The text encoder runs once per prompt; it stays on the CPU in fp32.
        t5 = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=dtype, device="cpu")
        t5.load_state_dict(torch.load(os.path.join(wan_dir, "models_t5_umt5-xxl-enc-bf16.pth"),
                                      map_location="cpu", weights_only=True))
        self.t5 = t5.eval().requires_grad_(False).float()
        tok_dir = os.path.join(wan_dir, "google", "umt5-xxl")
        self.tokenizer = HuggingfaceTokenizer(name=tok_dir if os.path.isdir(tok_dir) else "google/umt5-xxl",
                                              seq_len=512, clean="whitespace")

    # ------------------------------------------------------------------ conditioning
    @torch.no_grad()
    def encode_text(self, texts):
        ids, mask = self.tokenizer(texts, return_mask=True, add_special_tokens=True)
        seq_lens = mask.gt(0).sum(dim=1).long()
        ctx = self.t5(ids, mask)
        return [u[:v].to(self.dev, self.dtype) for u, v in zip(ctx, seq_lens)]

    @torch.no_grad()
    def image_condition(self, frame, lat_t, lat_h, lat_w):
        """frame [1, 3, H, W] in [-1, 1] -> y = [first-frame mask (4) | VAE latent of the padded clip (16)]."""
        H, W = frame.shape[-2:]
        padded = torch.zeros(1, 3, S.NUM_FRAMES, H, W, device=self.dev, dtype=self.dtype)
        padded[:, :, 0] = frame
        img_lat = self.vae.encode(padded, self.vae_scale).to(self.dev)
        mask = torch.zeros(1, 4, lat_t, lat_h, lat_w, device=self.dev, dtype=self.dtype)
        mask[:, :, 0] = 1.0
        return torch.cat([mask, img_lat], dim=1)

    # ------------------------------------------------------------------ sampling + read-out
    @torch.no_grad()
    def run(self, frame_rgb, instruction, query_hw, seed, full_video=False):
        """Sample up to the read step and capture the hooked activations there.

        frame_rgb : uint8 [480, 832, 3], the first frame at model resolution.
        query_hw  : long tensor [N, 2], (row, col) patch coordinates of the query points on the first frame.
        Returns {'q', 'k': [1, seq, heads, d] of the tracking block, 'hidden': {block: [seq, dim]},
                 'grid': (frames, rows, cols), 'latent': final latent or None, 'forwards': model evaluations}.
        With full_video the sampler continues to the last step and the final latent is returned for decoding."""
        from algorithms.wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

        assert frame_rgb.shape == (S.HEIGHT, S.WIDTH, 3), frame_rgb.shape
        dev, hi, dtype = self.dev, self.high_dev, self.dtype
        frame = (torch.from_numpy(frame_rgb).float().permute(2, 0, 1)[None] / 127.5 - 1.0).to(dtype).to(dev)
        vs, pt = self.vae_stride, self.patch
        lat_t = 1 + (S.NUM_FRAMES - 1) // vs[0]
        lat_h, lat_w = S.HEIGHT // vs[1], S.WIDTH // vs[2]
        gh, gw = lat_h // pt[1], lat_w // pt[2]
        seq_len, grid = lat_t * gh * gw, (lat_t, gh, gw)
        read = None
        with torch.amp.autocast("cuda", dtype=dtype):
            y = self.image_condition(frame, lat_t, lat_h, lat_w)
            ctx = self.encode_text([instruction])
            nctx = self.encode_text([S.NEGATIVE_PROMPT])
            y_hi, ctx_hi, nctx_hi = y.to(hi), [x.to(hi) for x in ctx], [x.to(hi) for x in nctx]
            sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
            sched.set_timesteps(S.SAMPLE_STEPS, device=dev, shift=S.SHIFT)
            gen = torch.Generator(device=dev).manual_seed(int(seed))
            z = torch.randn(1, 16, lat_t, lat_h, lat_w, device=dev, dtype=torch.float32, generator=gen).to(dtype)
            cached, since, forwards, prev_high, last = None, 10 ** 9, 0, None, S.SAMPLE_STEPS - 1
            for si, t in enumerate(sched.timesteps):
                use_high = t.item() >= S.EXPERT_BOUNDARY
                if si == S.READ_STEP:
                    gc.collect()
                    torch.cuda.empty_cache()
                    hooked, d_, zin, cin, yin = (self.hooked_high, hi, z.to(hi), ctx_hi, y_hi) if use_high \
                        else (self.hooked_low, dev, z, ctx, y)
                    kwargs = dict(x=zin, t=torch.full((1,), t, device=d_), context=cin, seq_len=seq_len, clip_fea=None, y=yin)
                    blocks = sorted(set(S.HIDDEN_BLOCKS) | {S.TRACK_BLOCK})
                    out = hooked.extract(kwargs, stop_layer=max(blocks), hidden_layers=S.HIDDEN_BLOCKS,
                                         qk_layers=(S.TRACK_BLOCK,), move_to_cpu=True)
                    read = dict(q=out["qk"][S.TRACK_BLOCK]["q"], k=out["qk"][S.TRACK_BLOCK]["k"],
                                hidden={L: out["hidden"][L][0] for L in S.HIDDEN_BLOCKS}, grid=grid,
                                timestep=float(t.item()), expert="high" if use_high else "low", device=d_)
                    del out
                    torch.cuda.empty_cache()
                    gc.collect()
                    if not full_video:
                        break
                recompute = (not S.REUSE_VELOCITY) or si == 0 or si == last or since >= 1 or cached is None \
                    or use_high != prev_high
                prev_high = use_high
                if recompute:
                    if use_high:
                        zi, ti = z.to(hi), torch.full((1,), t, device=hi)
                        fc = self.high(zi, t=ti, context=ctx_hi, seq_len=seq_len, clip_fea=None, y=y_hi)
                        fu = self.high(zi, t=ti, context=nctx_hi, seq_len=seq_len, clip_fea=None, y=y_hi)
                        flow = (fu + S.GUIDANCE * (fc - fu)).to(dev)
                        del zi, fc, fu
                    else:
                        te = torch.full((1,), t, device=dev)
                        fc = self.low(z, t=te, context=ctx, seq_len=seq_len, clip_fea=None, y=y)
                        fu = self.low(z, t=te, context=nctx, seq_len=seq_len, clip_fea=None, y=y)
                        flow = fu + S.GUIDANCE * (fc - fu)
                        del fc, fu
                    forwards += 2
                    cached, since = flow.detach(), 0
                else:
                    flow = cached
                    since += 1
                z = sched.step(flow, t, z.float()).prev_sample.to(dtype)
                torch.cuda.empty_cache()
        read["forwards"] = forwards
        read["latent"] = z if full_video else None
        return read

    @torch.no_grad()
    def read_recorded(self, frames_rgb, instruction, seed=None):
        """Read a recorded clip instead of a sampled one: its VAE latent is noised to the read step's noise
        level and passed once through the expert of that step (training features of the recorded domain).

        frames_rgb: uint8 [49, 480, 832, 3].  Returns the same dictionary as run()."""
        from algorithms.wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

        assert frames_rgb.shape == (S.NUM_FRAMES, S.HEIGHT, S.WIDTH, 3), frames_rgb.shape
        dev, dtype = self.dev, self.dtype
        pix = (torch.from_numpy(frames_rgb).float().permute(3, 0, 1, 2)[None] / 127.5 - 1.0).to(dtype).to(dev)
        vs, pt = self.vae_stride, self.patch
        lat_t = 1 + (S.NUM_FRAMES - 1) // vs[0]
        lat_h, lat_w = S.HEIGHT // vs[1], S.WIDTH // vs[2]
        gh, gw = lat_h // pt[1], lat_w // pt[2]
        sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        sched.set_timesteps(S.SAMPLE_STEPS, device="cpu", shift=S.SHIFT)
        t_read = sched.timesteps[S.READ_STEP].item()
        use_high = t_read >= S.EXPERT_BOUNDARY
        hooked, d_ = (self.hooked_high, self.high_dev) if use_high else (self.hooked_low, dev)
        with torch.amp.autocast("cuda", dtype=dtype):
            z0 = self.vae.encode(pix, self.vae_scale).to(dev)
            y = self.image_condition(pix[:, :, 0], lat_t, lat_h, lat_w)
            ctx = self.encode_text([instruction])
            if seed is not None:
                torch.manual_seed(int(seed))
            sigma = t_read / 1000.0
            zin = z0 * (1.0 - sigma) + torch.randn_like(z0) * sigma
            kwargs = dict(x=zin.to(d_), t=torch.full((1,), t_read, device=d_), context=[c.to(d_) for c in ctx],
                          seq_len=lat_t * gh * gw, clip_fea=None, y=y.to(d_))
            blocks = sorted(set(S.HIDDEN_BLOCKS) | {S.TRACK_BLOCK})
            out = hooked.extract(kwargs, stop_layer=max(blocks), hidden_layers=S.HIDDEN_BLOCKS,
                                 qk_layers=(S.TRACK_BLOCK,), move_to_cpu=False)
        return dict(q=out["qk"][S.TRACK_BLOCK]["q"], k=out["qk"][S.TRACK_BLOCK]["k"],
                    hidden={L: out["hidden"][L][0] for L in S.HIDDEN_BLOCKS}, grid=(lat_t, gh, gw),
                    timestep=float(t_read), expert="high" if use_high else "low", device=d_, forwards=1, latent=None)

    @torch.no_grad()
    def decode(self, latent):
        """Final latent -> uint8 video [T, H, W, 3]."""
        with torch.amp.autocast("cuda", dtype=self.dtype):
            vid = self.vae.decode(latent.to(self.dev, self.dtype), self.vae_scale)
        return ((vid[0].float().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 3, 0).cpu().numpy()


def model_frame(image_rgb, letterbox=False):
    """Native image -> the 832x480 first frame (stretched, or letter-boxed when the aspect ratio must be kept)."""
    import cv2
    if not letterbox:
        return cv2.resize(image_rgb, (S.WIDTH, S.HEIGHT), interpolation=cv2.INTER_AREA)
    s = min(S.WIDTH / image_rgb.shape[1], S.HEIGHT / image_rgb.shape[0])
    nw, nh = int(round(image_rgb.shape[1] * s)), int(round(image_rgb.shape[0] * s))
    canvas = np.zeros((S.HEIGHT, S.WIDTH, 3), image_rgb.dtype)
    x0, y0 = (S.WIDTH - nw) // 2, (S.HEIGHT - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def query_patches(points_px, native_wh, grid, letterbox=False):
    """Query points in native pixels [N, 2] (x, y) -> (row, col) patch coordinates on the model grid."""
    nw, nh = float(native_wh[0]), float(native_wh[1])
    _, gh, gw = grid
    W, H = S.WIDTH, S.HEIGHT
    p = np.asarray(points_px, np.float64)
    if letterbox:
        s = min(W / nw, H / nh)
        x, y = p[:, 0] * s + (W - nw * s) / 2, p[:, 1] * s + (H - nh * s) / 2
    else:
        x, y = p[:, 0] * W / nw, p[:, 1] * H / nh
    col = np.clip(x // (W // gw), 0, gw - 1)
    row = np.clip(y // (H // gh), 0, gh - 1)
    return torch.from_numpy(np.stack([row, col], 1)).long()
