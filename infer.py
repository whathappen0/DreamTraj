#!/usr/bin/env python3
"""DreamTraj inference: image + instruction + object name -> 6-DoF object trajectory.

    python infer.py --image photo.jpg --instruction "Lift the mug and pour it to the left." --object "mug"

The video model is sampled only up to the read step; no video is rendered unless --video is given.
Writes <out>/<image name>/trajectory.json and trajectory.png (the path drawn on the input image).
See run_examples.py for ready-to-run inputs.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

from dreamtraj import settings as S

ROOT = os.path.dirname(os.path.abspath(__file__))


def env(name, default):
    return os.environ.get(name, default)


def add_input_args(ap):
    g = ap.add_argument_group("input")
    g.add_argument("--image", required=True)
    g.add_argument("--instruction", required=True)
    g.add_argument("--object", required=True, help="name of the object to move, used to find it in the image")
    g.add_argument("--seed", type=int, default=0, help="noise seed of the video model")
    g.add_argument("--letterbox", action="store_true", help="keep the aspect ratio (black bars) instead of stretching to 832x480")


def add_model_args(ap):
    g = ap.add_argument_group("output")
    g.add_argument("--out", default="outputs")
    g.add_argument("--video", action="store_true", help="also finish sampling and save the generated video")
    g.add_argument("--save-features", action="store_true", help="also save the Reader inputs (features.npz)")
    g = ap.add_argument_group("reader")
    g.add_argument("--fold", type=int, help="use one fold checkpoint instead of the median over all")
    g.add_argument("--draws", type=int, default=1, help="sampler draws per checkpoint (the median is returned)")
    g.add_argument("--reader-seed", type=int, default=0)
    g = ap.add_argument_group("models (flags override the environment variables in brackets)")
    g.add_argument("--wan-dir", default=env("DREAMTRAJ_WAN", os.path.join(ROOT, "checkpoints", "Wan2.2-I2V-A14B")), help="[DREAMTRAJ_WAN]")
    g.add_argument("--wan-code", default=env("DREAMTRAJ_WAN_CODE", os.path.join(ROOT, "third_party", "large-video-planner")),
                   help="checkout of the Large Video Planner repository [DREAMTRAJ_WAN_CODE]")
    g.add_argument("--reader", default=env("DREAMTRAJ_READER", os.path.join(ROOT, "checkpoints", "reader")), help="[DREAMTRAJ_READER]")
    g.add_argument("--gdino", default=env("DREAMTRAJ_GDINO", "IDEA-Research/grounding-dino-base"), help="[DREAMTRAJ_GDINO]")
    g.add_argument("--sam2", default=env("DREAMTRAJ_SAM2", os.path.join(ROOT, "checkpoints", "sam2_hiera_large.pt")), help="[DREAMTRAJ_SAM2]")
    g.add_argument("--sam2-config", default="configs/sam2/sam2_hiera_l.yaml")
    g.add_argument("--siglip", default=env("DREAMTRAJ_SIGLIP", "google/siglip2-base-patch16-224"), help="[DREAMTRAJ_SIGLIP]")
    g.add_argument("--da3", default=env("DREAMTRAJ_DA3", "depth-anything/DA3METRIC-LARGE"), help="[DREAMTRAJ_DA3]")
    g.add_argument("--da3-python", default=env("DREAMTRAJ_DA3_PYTHON", ""),
                   help="interpreter of a separate Depth Anything 3 environment [DREAMTRAJ_DA3_PYTHON]")
    g.add_argument("--device", default="cuda")
    g.add_argument("--high-device", default=None, help="put the high-noise expert on a second GPU")


def make_job(name, image, instruction, object, seed=0, letterbox=False):
    bgr = cv2.imread(image)
    if bgr is None:
        sys.exit(f"cannot read {image}")
    return dict(name=name, image=image, instruction=instruction.strip(), object=object.strip(), seed=int(seed),
                letterbox=bool(letterbox), bgr=bgr, rgb=np.ascontiguousarray(bgr[:, :, ::-1]))


def free():
    gc.collect()
    torch.cuda.empty_cache()


def locate(jobs, a):
    from dreamtraj.grounding import ObjectLocator, query_points
    loc = ObjectLocator(a.gdino, a.sam2, a.sam2_config, a.device)
    for j in jobs:
        mask, score = loc.mask(j["rgb"], j["object"])
        if mask is None:
            sys.exit(f"[{j['name']}] '{j['object']}' was not found in the image")
        j["points"] = query_points(mask, letterbox=j["letterbox"])
        if len(j["points"]) < 4:
            sys.exit(f"[{j['name']}] the mask of '{j['object']}' is too small ({len(j['points'])} query points)")
        print(f"[{j['name']}] {j['object']}: score {score:.2f}, {len(j['points'])} query points", flush=True)
    del loc
    free()


def anchors(jobs, a):
    if a.da3_python:
        for j in jobs:
            with tempfile.TemporaryDirectory() as tmp:
                np.save(os.path.join(tmp, "points.npy"), j["points"])
                out = os.path.join(tmp, "anchor.json")
                subprocess.run([a.da3_python, "-m", "dreamtraj.anchor", "--image", os.path.abspath(j["image"]),
                                "--points", os.path.join(tmp, "points.npy"), "--model", a.da3, "--out", out],
                               check=True, cwd=ROOT)
                j["anchor"] = json.load(open(out))
    else:
        from depth_anything_3.api import DepthAnything3
        from dreamtraj.anchor import estimate_anchor
        da3 = DepthAnything3.from_pretrained(a.da3).to(a.device).eval()
        for j in jobs:
            j["anchor"] = estimate_anchor(j["rgb"], j["points"], da3=da3)
        del da3
        free()
    for j in jobs:
        A = j["anchor"]
        print(f"[{j['name']}] anchor: focal {A['fx']:.0f} px, depth {A['z0']:.2f} m", flush=True)


def read_latents(jobs, a):
    import imageio.v2 as iio
    from dreamtraj.backbone import WanBackbone, model_frame, query_patches
    from dreamtraj.features import reader_inputs
    wan = WanBackbone(a.wan_dir, a.wan_code, a.device, a.high_device)
    grid = (1 + (S.NUM_FRAMES - 1) // 4, S.HEIGHT // 16, S.WIDTH // 16)
    for j in jobs:
        h, w = j["rgb"].shape[:2]
        qhw = query_patches(j["points"], (w, h), grid, j["letterbox"])
        t0 = time.time()
        read = wan.run(model_frame(j["rgb"], j["letterbox"]), j["instruction"], qhw, j["seed"], full_video=a.video)
        j["context"], j["geometry"] = reader_inputs(read, qhw)
        print(f"[{j['name']}] read at step {S.READ_STEP} (t={read['timestep']:.0f}, {read['expert']}-noise expert) "
              f"after {read['forwards']} model evaluations, {time.time() - t0:.0f} s", flush=True)
        if a.video:
            os.makedirs(os.path.join(a.out, j["name"]), exist_ok=True)
            iio.mimwrite(os.path.join(a.out, j["name"], "generated.mp4"), list(wan.decode(read["latent"])), fps=S.FPS,
                         codec="libx264", pixelformat="yuv420p", output_params=["-movflags", "+faststart"])
        del read
        free()
    del wan
    free()


def read_trajectories(jobs, a):
    from dreamtraj.reader import load_readers, predict, tokens_to_trajectory
    from dreamtraj.text import embed_instructions
    from dreamtraj.viz import draw_path
    text = embed_instructions([j["instruction"] for j in jobs], a.siglip)
    readers = load_readers(a.reader, a.device, a.fold)
    for j, emb in zip(jobs, text):
        tokens = predict(readers, j["context"], j["geometry"], emb, draws=a.draws, seed=a.reader_seed)
        xyz, rot, pix = tokens_to_trajectory(tokens, j["anchor"])
        out = os.path.join(a.out, j["name"])
        os.makedirs(out, exist_ok=True)
        if a.save_features:
            np.savez(os.path.join(out, "features.npz"), context=j["context"], geometry=j["geometry"], text=emb)
        json.dump(dict(instruction=j["instruction"], object=j["object"], frames=list(S.KEYFRAMES), fps=S.FPS,
                       position_m=xyz.tolist(), rotation=rot.tolist(), pixel=pix.tolist(), tokens=tokens.tolist(),
                       anchor=j["anchor"],
                       conventions="camera frame of the input image (x right, y down, z forward); position_m is the object "
                                   "origin in metres; rotation is R0^T R_t, relative to the first frame; pixel is the "
                                   "projected path in input-image pixels; tokens are [du, dv, log(z/z0), r6d]"),
                  open(os.path.join(out, "trajectory.json"), "w"), indent=1)
        cv2.imwrite(os.path.join(out, "trajectory.png"), draw_path(j["bgr"], pix))
        move = np.linalg.norm(xyz[-1] - xyz[0]) * 100
        print(f"[{j['name']}] -> {out}/trajectory.json  (end-to-start displacement {move:.1f} cm)", flush=True)


def run(jobs, a):
    locate(jobs, a)
    anchors(jobs, a)
    read_latents(jobs, a)
    read_trajectories(jobs, a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_args(ap)
    add_model_args(ap)
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.image))[0]
    run([make_job(name, a.image, a.instruction, a.object, a.seed, a.letterbox)], a)


if __name__ == "__main__":
    main()
