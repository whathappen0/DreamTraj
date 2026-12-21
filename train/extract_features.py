#!/usr/bin/env python3
"""Extract the Reader's input features from a video clip.

    python train/extract_features.py --frames clip_frames/ --instruction "Pour the kettle into the cup." \\
        --object "kettle" --out feats/clip_0001

The clip is resampled to 49 frames at 832x480, encoded, noised to the read step's noise level and passed once
through the frozen video model.  Writes <out>/features.npz, the input of train/build_cache.py.
"""
import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dreamtraj import settings as S                     # noqa: E402


def main():
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="folder with the clip's frames (sorted by name)")
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--object", help="object name, to locate it in the first frame")
    ap.add_argument("--points", help=".npy with [N, 2] (x, y) query points on the first frame, instead of --object")
    ap.add_argument("--letterbox", action="store_true")
    ap.add_argument("--seed", type=int, help="seed of the noise added to the clip's latent (random by default)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wan-dir", default=env("DREAMTRAJ_WAN", os.path.join(ROOT, "checkpoints", "Wan2.2-I2V-A14B")))
    ap.add_argument("--wan-code", default=env("DREAMTRAJ_WAN_CODE", os.path.join(ROOT, "third_party", "large-video-planner")))
    ap.add_argument("--gdino", default=env("DREAMTRAJ_GDINO", "IDEA-Research/grounding-dino-base"))
    ap.add_argument("--sam2", default=env("DREAMTRAJ_SAM2", os.path.join(ROOT, "checkpoints", "sam2_hiera_large.pt")))
    ap.add_argument("--sam2-config", default="configs/sam2/sam2_hiera_l.yaml")
    ap.add_argument("--siglip", default=env("DREAMTRAJ_SIGLIP", "google/siglip2-base-patch16-224"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not (a.object or a.points):
        sys.exit("give --object or --points")

    from dreamtraj.backbone import WanBackbone, model_frame, query_patches
    from dreamtraj.features import reader_inputs
    from dreamtraj.text import embed_instructions

    names = sorted(f for f in os.listdir(a.frames) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    pick = np.linspace(0, len(names) - 1, S.NUM_FRAMES).round().astype(int)
    native = [cv2.imread(os.path.join(a.frames, names[i]))[:, :, ::-1] for i in pick]
    h, w = native[0].shape[:2]
    if a.points:
        points = np.load(a.points)
    else:
        from dreamtraj.grounding import ObjectLocator, query_points
        mask, _ = ObjectLocator(a.gdino, a.sam2, a.sam2_config, a.device).mask(np.ascontiguousarray(native[0]), a.object)
        if mask is None:
            sys.exit(f"'{a.object}' was not found in the first frame")
        points = query_points(mask, letterbox=a.letterbox)
    frames = np.stack([model_frame(np.ascontiguousarray(f), a.letterbox) for f in native])
    grid = (1 + (S.NUM_FRAMES - 1) // 4, S.HEIGHT // 16, S.WIDTH // 16)
    qhw = query_patches(points, (w, h), grid, a.letterbox)
    wan = WanBackbone(a.wan_dir, a.wan_code, a.device)
    context, geometry = reader_inputs(wan.read_recorded(frames, a.instruction.strip(), a.seed), qhw, recorded=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "features.npz"), context=context, geometry=geometry,
             text=embed_instructions([a.instruction], a.siglip)[0])
    print(f"-> {a.out}/features.npz")


if __name__ == "__main__":
    main()
