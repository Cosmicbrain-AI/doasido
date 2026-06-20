# DO AS I DO (reproduction scaffold)

[![ci](https://github.com/OWNER/doasido/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/doasido/actions/workflows/ci.yml)

> Replace `OWNER` in this badge and in `CITATION.cff` with your GitHub username or org once the remote exists.

A from-the-paper implementation of **"Do as I Do: Dexterous Manipulation Data from Everyday Human Videos"** (Paliwal, Etukuru, Liang, Abbeel, Shafiullah, Malik. UC Berkeley, arXiv:2606.19333). The paper reconstructs and retargets monocular RGB human videos onto multi-fingered robot hands. The authors did not release code, so the novel algorithms here are implemented directly from the paper text and Table 4.

## What this is, and what it is not

Read this part before anything else.

This repo is the honest, professional way to reproduce a paper that orchestrates roughly nine separate foundation models. It gives you:

1. **The paper's novel algorithms, implemented and unit-tested.** Guided-diffusion object tracking (Eq. 1), adaptive guidance from point tracks, SE(3)-clustering candidate selection (Eq. 3), hand-object alignment, and the three retargeting innovations (warmup, random force perturbation, transition reward) on top of an annealed MPPI optimizer. These run today on CPU and have tests.
2. **A clean adapter for every foundation model**, so the real models plug in with a one-line swap once you install them and download weights.
3. **Full orchestration** for all three stages (reconstruction, retargeting, deployment) plus the Section 4.5 data-filtering playbook.

It is **not** a turnkey system that reconstructs robot trajectories the moment you clone it. Nobody can ship SAM 3D's weights inside a repo, and a real end-to-end run needs a CUDA GPU, the upstream models installed, and their weights downloaded. The synthetic "mock" backends let you exercise every line of orchestration without any of that, but their output is not physically meaningful.

## Status at a glance

| Component | Status |
|---|---|
| SE(3) math, adaptive guidance, SE(3) clustering | implemented, tested |
| Guided-diffusion blend (Eq. 1) | implemented, tested (mock backbone) |
| Hand-object alignment | implemented, tested |
| MPPI optimizer + reward stack + transition reward | implemented, tested |
| Warmup steps, random force perturbation | implemented, tested |
| Data-filtering playbook (Sec 4.5) | implemented, tested |
| Reconstruction + retargeting orchestration | implemented, runs on mocks |
| SAM 3 / SAM 3D / MoGe / HaWoR / BootsTAPIR / GeoCalib adapters | interface complete, need weights |
| MuJoCo Warp sim, mink IK, digital twin | interface complete, need your robot MJCF |

## Install and smoke test (no GPU, no weights)

```bash
pip install -r requirements.txt        # core is just numpy/scipy/pyyaml/pytest
pip install -e .
pytest -q                              # 15 tests, all green
python scripts/run_full_pipeline.py --mock
```

The mock run executes reconstruction, retargeting, and deployment alignment on synthetic frames and prints the trajectory shapes and success metrics.

## Architecture

```
doasido/
  types.py                       Pose, HandObjectTrajectory, RobotTrajectory
  utils/se3.py                   quaternion/rotation math, weighted SE(3) distance (Eq. 3), SVD 2D fit
  reconstruction/
    adapters/                    SAM3 / MoGe / SAM3D / HaWoR / BootsTAPIR / GeoCalib + mocks
    adaptive_guidance.py         alpha_p from point tracks (clamped affine on |dtheta|)
    guided_diffusion_tracker.py  Eq. 1 blended Euler sampler over SAM3D's flow field
    pose_selection.py            SE(3) clustering + mask-IoU consensus (and exact log-density ref)
    alignment.py                 scale resolution + 1-D least-squares depth placement + gravity
    pipeline.py                  orchestrates RGB video -> 4D hand-object trajectory
  retargeting/
    kinematic.py                 mink fingertip-matching reference, multi-init robustness
    mppi.py                      annealed MPPI (builds on SPIDER), reference seam blending
    rewards.py                   tracking + penetration + transition rewards (Table 4)
    perturbation.py              warmup steps + random force perturbation
    sim.py                       MuJoCo Warp adapter + a mock spring sim
    pipeline.py                  orchestrates 4D trajectory -> robot controls
  deployment/
    pipeline.py                  arm+hand IK, digital twin, workspace alignment, 50 Hz streaming
  data/
    filtering.py                 Section 4.5 yield audit as a reusable filter
```

Data flows as: `RGB frames -> HandObjectTrajectory -> RobotTrajectory -> hardware commands`.

## Dependencies (the foundation models)

Each is isolated behind an adapter in `doasido/reconstruction/adapters/foundation.py` (and `retargeting/sim.py`, `retargeting/kinematic.py`, `deployment/pipeline.py`). Install per upstream instructions, download weights, and set the paths in `configs/default.yaml`.

| Model | Repo | Used for |
|---|---|---|
| SAM 3 | facebookresearch/sam3 | hand + object segmentation |
| MoGe | microsoft/MoGe | metric depth + intrinsics + pointmap |
| SAM 3D | facebookresearch/sam-3d-objects | object mesh + flow-matching backbone |
| HaWoR | ThunderVVV/HaWoR | world-space hand mesh + joints |
| BootsTAPIR | google-deepmind/tapnet | 2D point tracking for adaptive guidance |
| GeoCalib | cvg/GeoCalib | single-image gravity for trajectory alignment |
| MuJoCo Warp | google-deepmind/mujoco_warp | GPU-parallel retargeting sim |
| mink | kevinzakka/mink | kinematic IK (reference + deployment) |
| CoACD | SarahWeiii/CoACD | convex decomposition of object meshes |

A missing dependency raises a `MissingDependency` error that tells you the exact pip line and weight source, so you discover gaps immediately rather than mid-run.

## Running for real

1. Install the foundation models above and download their weights.
2. Build a MuJoCo MJCF of your robot: arms + multi-fingered hand, object meshes convex-decomposed with CoACD and dilated by 2 mm (Appendix B). Point `models.robot_mjcf` at it.
3. Implement the three `NotImplementedError` integration points that are specific to your asset and cannot be guessed:
   - `MinkFingertipSolver.__call__` (fingertip IK tasks for your hand),
   - `MuJoCoWarpSim.__init__` (model/data/weld handles for your MJCF),
   - `DigitalTwin.validate` and `ArmHandIK.solve` (collision flags and arm IK).
4. Remove the guard in `scripts/run_full_pipeline.py` and run with `--config configs/default.yaml --video your_clip.mp4`.

The novel algorithms need no changes; the work left is asset-specific glue plus the weight downloads, which is inherent to the task and not something any generated repo can do for you.

## Mapping to the paper

- Eq. 1 (guided blend): `guided_diffusion_tracker._guided_step`
- alpha_p schedule: `adaptive_guidance.compute_alpha_schedule`
- Eq. 3 (weighted SE(3) distance) + clustering: `utils/se3.se3_distance`, `pose_selection.select_pose`
- Eq. 2 (exact log-density reference selector): `pose_selection.log_density_select`
- hand-object alignment: `alignment.align_object_to_hand`
- warmup / perturbation / transition reward: `perturbation`, `rewards.transition_penalty`
- Table 4 hyperparameters: `configs/default.yaml` and the dataclass defaults
- Section 4.5 yield audit: `data/filtering.run_playbook`

## Citation

If you build on the method, cite the original authors:

```
@article{paliwal2026doasido,
  title   = {Do as I Do: Dexterous Manipulation Data from Everyday Human Videos},
  author  = {Paliwal, Bhawna and Etukuru, Haritheja and Liang, William and
             Abbeel, Pieter and Shafiullah, Nur Muhammad and Malik, Jitendra},
  journal = {arXiv preprint arXiv:2606.19333},
  year    = {2026}
}
```

This scaffold is an independent reimplementation and is not affiliated with or endorsed by the authors.
