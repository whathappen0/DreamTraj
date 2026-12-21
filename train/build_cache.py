#!/usr/bin/env python3
"""Assemble a training cache for train/train_reader.py.

    python train/build_cache.py --manifest samples.jsonl --out cache.npz

Each line of the manifest is a JSON object:
    {"features": "feats/clip_0001/features.npz", "poses": "clip_0001_poses.npy", "domain": 0, "group": 0}
`features` was written by train/extract_features.py (domain 0) or by `infer.py --save-features` (domain 1);
`poses` holds object-to-camera transforms [49, 4, 4] or [13, 4, 4] of the same clip in the camera frame of its
first frame; `group` marks samples that share a source clip.  `domain` (default 1) and `group` are optional.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dreamtraj import settings as S                     # noqa: E402
from dreamtraj.reader import poses_to_tokens            # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cols = {k: [] for k in ("context", "geometry", "tokens", "text", "domain", "anchor", "group")}
    skipped = 0
    for n, line in enumerate(open(a.manifest)):
        if not line.strip():
            continue
        item = json.loads(line)
        f = np.load(item["features"])
        poses = np.load(item["poses"])
        if len(poses) == S.NUM_FRAMES:
            poses = poses[list(S.KEYFRAMES)]
        tokens, anchor = poses_to_tokens(poses)
        if tokens is None or not np.isfinite(tokens).all():
            skipped += 1
            continue
        for k, v in (("context", f["context"]), ("geometry", f["geometry"]), ("tokens", tokens), ("text", f["text"]),
                     ("domain", int(item.get("domain", 1))), ("anchor", anchor), ("group", int(item.get("group", n)))):
            cols[k].append(v)
    np.savez(a.out, context=np.stack(cols["context"]).astype(np.float16), geometry=np.stack(cols["geometry"]).astype(np.float32),
             tokens=np.stack(cols["tokens"]), text=np.stack(cols["text"]).astype(np.float32), domain=np.array(cols["domain"], np.int8),
             anchor=np.stack(cols["anchor"]), group=np.array(cols["group"], np.int64))
    print(f"{len(cols['tokens'])} samples -> {a.out}" + (f" ({skipped} skipped: object behind the camera)" if skipped else ""))


if __name__ == "__main__":
    main()
