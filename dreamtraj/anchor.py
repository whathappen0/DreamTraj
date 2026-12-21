"""Metric anchor of the trajectory: camera intrinsics and the object's depth in the input image,
estimated with Depth Anything 3 (metric).  The Reader's tokens are relative to this anchor.

Depth Anything 3 has its own dependencies; if it is not importable in the main environment, run this
file with another interpreter (infer.py does that for you with --da3-python):

    python -m dreamtraj.anchor --image IMG --points points.npy --model DA3METRIC-LARGE --out anchor.json
"""
import argparse
import json

import numpy as np


def estimate_anchor(image_rgb, points_px, model="depth-anything/DA3METRIC-LARGE", device="cuda", da3=None):
    """image_rgb uint8 [H, W, 3]; points_px [N, 2] (x, y) query points on the object.
    Returns dict(fx, fy, cx, cy, width, height, u0, v0, z0, anchor_px)."""
    import torch
    if da3 is None:
        from depth_anything_3.api import DepthAnything3
        da3 = DepthAnything3.from_pretrained(model).to(device).eval()
    nh, nw = image_rgb.shape[:2]
    with torch.no_grad():
        pred = da3.inference(image=[np.ascontiguousarray(image_rgb)], process_res=504)
    depth = np.asarray(pred.depth[0], np.float32)
    dh, dw = depth.shape
    if pred.intrinsics is not None:
        K = np.asarray(pred.intrinsics[0], np.float64)
        fx, fy = float(K[0, 0]) * nw / dw, float(K[1, 1]) * nh / dh
        cx, cy = float(K[0, 2]) * nw / dw, float(K[1, 2]) * nh / dh
    else:
        fx = fy = 0.7 * nw
        cx, cy = nw / 2.0, nh / 2.0
    p = np.asarray(points_px, np.float64)
    yy = np.clip((p[:, 1] * dh / nh).astype(int), 0, dh - 1)
    xx = np.clip((p[:, 0] * dw / nw).astype(int), 0, dw - 1)
    z0 = float(np.median(depth[yy, xx]))
    u0px, v0px = float(p[:, 0].mean()), float(p[:, 1].mean())
    return dict(fx=fx, fy=fy, cx=cx, cy=cy, width=nw, height=nh, u0=(u0px - cx) / fx, v0=(v0px - cy) / fy, z0=z0,
                anchor_px=[u0px, v0px])


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--points", required=True, help=".npy with [N, 2] (x, y) pixel coordinates")
    ap.add_argument("--model", default="depth-anything/DA3METRIC-LARGE")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rgb = cv2.imread(a.image)[:, :, ::-1]
    json.dump(estimate_anchor(rgb, np.load(a.points), a.model), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
