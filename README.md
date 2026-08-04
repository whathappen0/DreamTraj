# DreamTraj

**Generating 6-DoF Object Trajectories by Reading Unrendered Video Diffusion Latents**

DreamTraj predicts a 6-DoF object trajectory from **a single RGB image and one
language instruction** — no video, no depth sensor, no CAD model at inference.
Instead of generating a video and recovering motion from the pixels, it reads
motion directly from the internal representations of a frozen image-to-video
diffusion model at an early denoising step.

**Paper:** https://arxiv.org/abs/2608.00486

**Project page:** https://whathappen0.github.io/DreamTraj/

The project page includes the method overview, the main video, and an
interactive 3-D viewer: the scene is reconstructed from the single input frame
and the object is placed at the 13 predicted poses, so you can orbit the camera
and scrub through the trajectory.

## Contents

- `docs/` — the project page (served by GitHub Pages).

Code and the MOVE dataset will be added here.
