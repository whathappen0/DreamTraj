# DreamTraj

**Generating 6-DoF Object Trajectories by Reading Unrendered Video Diffusion Latents**

![AAAI 2027](https://img.shields.io/badge/AAAI-2027-2ea44f)

[Paper](https://arxiv.org/abs/2608.00486) · [Project page](https://whathappen0.github.io/DreamTraj/) · [Reader checkpoints](https://huggingface.co/dts1347/DreamTraj) · [MOVE dataset](https://huggingface.co/datasets/dts1347/MOVE)

DreamTraj predicts a 6-DoF object trajectory from **a single RGB image and one
language instruction** — no video, no depth sensor, no CAD model at inference.
Instead of generating a video and recovering motion from the pixels, it reads
motion directly from the internal representations of a frozen image-to-video
diffusion model at an early denoising step: the video model is sampled for 16 of
40 steps, a small Reader turns what is read there into 13 object poses, and no
frame is ever decoded.

## Installation

```bash
git clone https://github.com/whathappen0/DreamTraj && cd DreamTraj 
conda create -n dreamtraj python=3.12 -y && conda activate dreamtraj
pip install torch torchvision                      # a CUDA build; tested with torch 2.9.1
pip install -r requirements.txt
```

The video model is Wan2.2-I2V-A14B, run with the Wan code of
[Large Video Planner](https://github.com/buoyancy99/large-video-planner):

```bash
git clone https://github.com/buoyancy99/large-video-planner third_party/large-video-planner
```

**Model weights.**

| Model | Where to get it | Default location (flag) |
|---|---|---|
| Wan2.2-I2V-A14B (frozen video model) | [Wan-AI/Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) | `checkpoints/Wan2.2-I2V-A14B` (`--wan-dir`) |
| DreamTraj Reader, 5 folds, 174 MB | [dts1347/DreamTraj](https://huggingface.co/dts1347/DreamTraj) or [Baidu Netdisk](https://pan.baidu.com/s/1uQh8mfQEEAYJOLtmyCKayg?pwd=move) (code `move`) | `checkpoints/reader` (`--reader`) |
| SAM 2 (Hiera-L) | `sam2_hiera_large.pt` from [facebook/sam2-hiera-large](https://huggingface.co/facebook/sam2-hiera-large) | `checkpoints/sam2_hiera_large.pt` (`--sam2`) |
| GroundingDINO (base) | downloaded automatically: `IDEA-Research/grounding-dino-base` | (`--gdino`) |
| SigLIP 2 (base) | downloaded automatically: `google/siglip2-base-patch16-224` | (`--siglip`) |
| Depth Anything 3 (metric, large) | downloaded automatically: `depth-anything/DA3METRIC-LARGE` | (`--da3`) |

```bash
hf download dts1347/DreamTraj --local-dir checkpoints/reader
hf download Wan-AI/Wan2.2-I2V-A14B --local-dir checkpoints/Wan2.2-I2V-A14B
hf download facebook/sam2-hiera-large sam2_hiera_large.pt --local-dir checkpoints
```

**Depth Anything 3** gives the metric scale of the trajectory (camera focal length and the
object's depth in the input image). Install it following
[its repository](https://github.com/ByteDance-Seed/Depth-Anything-3). If its dependencies
conflict with the environment above, install it in an environment of its own and pass that
interpreter with `--da3-python /path/to/da3/bin/python`.

**Hardware.** With both Wan experts on one GPU, inference peaks at about 80 GB of GPU memory;
`--high-device cuda:1` puts the high-noise expert on a second GPU. Once the models are loaded, one
trajectory takes about 2 minutes on an RTX PRO 6000.

## Inference

Try the examples:

```bash
python run_examples.py                       # teapot, knife, round_plate
python run_examples.py keyboard kettle       # or pick by name; "all" runs every example
```

Run on your own image:

```bash
python infer.py --image photo.jpg \
    --instruction "Lift the mug and pour it to the left." \
    --object "mug"
```

`--object` names the object to move; it is located with GroundingDINO and SAM 2. `--seed` is the
noise seed of the video model: different seeds give different plausible motions for the same
image and instruction.

Each run writes `outputs/<name>/trajectory.json` and `trajectory.png` (the path drawn on the input
image). Add `--video` to also finish sampling and save the generated video (the trajectory itself
never needs it), or `--save-features` to keep the Reader inputs.

`trajectory.json` holds 13 poses at video frames `0, 1, 5, 9, …, 45` (16 fps), in the camera
frame of the input image (x right, y down, z forward):

| Field | Shape | Meaning |
|---|---|---|
| `position_m` | 13 × 3 | object position in metres |
| `rotation` | 13 × 3 × 3 | rotation relative to the first frame, `R0ᵀ Rt` |
| `pixel` | 13 × 2 | the path projected into the input image |
| `tokens` | 13 × 9 | raw Reader output `[du, dv, log(z/z0), 6-D rotation]` |
| `anchor` | — | intrinsics and the object's initial bearing and depth used for the conversion |

## Training

The Reader is trained on latents of the frozen video model, so these have to be extracted first by
running its forward pass. The code is in `train/`:

- `extract_features.py` runs the forward pass on a clip and saves the latents,
- `build_cache.py` packs them together with the pose labels,
- `train_reader.py` trains the Reader with 5-fold cross-fitting.

Usage is described at the top of each script.

## MOVE dataset

We release the model-generated part of MOVE: 2,063 trajectories labelled on videos that
Wan2.2 generated from a first frame and an instruction.

Download from [Hugging Face](https://huggingface.co/datasets/dts1347/MOVE) or [Baidu Netdisk](https://pan.baidu.com/s/1uQh8mfQEEAYJOLtmyCKayg?pwd=move) (code `move`).

| File | Content |
|---|---|
| `metadata.jsonl` | one line per sample: `id`, `instruction`, `object`, `source` (corpus of the first frame), `group` (samples generated from the same first frame share it) |
| `trajectories.npz` | `tokens` [N, 13, 9] pose tokens, `anchor` [N, 3] initial bearing and depth `(u0, v0, z0)`, `intrinsics` [N, 4] `(fx, fy, cx, cy)` at 832 × 480 (NaN for two samples), `frames` the 13 video frames |

`dreamtraj.reader.tokens_to_trajectory` converts `tokens` and `anchor` into metric positions and
rotations.

## Citation

```bibtex
@article{ding2026dreamtraj,
  title   = {DreamTraj: Generating 6-DoF Object Trajectories by Reading Unrendered Video Diffusion Latents},
  author  = {Ding, Tongsheng and Luo, Zhen and Yang, Yixuan and Wang, Boyu and Xie, Luyang and Yang, Jinyu and Zheng, Feng},
  journal = {arXiv preprint arXiv:2608.00486},
  year    = {2026}
}
```

## Acknowledgements

DreamTraj builds on [Wan2.2](https://github.com/Wan-Video/Wan2.2),
[Large Video Planner](https://github.com/buoyancy99/large-video-planner),
[SAM 2](https://github.com/facebookresearch/sam2),
[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO),
[SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) and
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3).
The first frames of MOVE come from HOI4D, TACO, HOT3D, OakInk2, H2O and FPHA; please follow the
licences of these corpora when using the data.
