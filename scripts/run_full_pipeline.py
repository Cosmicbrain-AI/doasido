#!/usr/bin/env python3
"""Run the full DO AS I DO pipeline: video -> reconstruction -> retargeting -> deployment.

Usage:
    # smoke test on synthetic data, no weights needed:
    python scripts/run_full_pipeline.py --mock

    # real run (requires installed foundation models + weights + a GPU):
    python scripts/run_full_pipeline.py --config configs/default.yaml --video path/to/clip.mp4

This script is deliberately explicit about which adapter is used where, so the
swap between mock and real backends is a one-line change per model.
"""

from __future__ import annotations

import argparse

import numpy as np


def build_mock_stack():
    from doasido.reconstruction.adapters import mocks
    return dict(
        segmenter=mocks.MockSegmentation(),
        depth=mocks.MockDepth(),
        hand_tracker=mocks.MockHandTracker(),
        object_model=mocks.MockObjectModel(),
        point_tracker=mocks.MockPointTracker(),
    )


def build_real_stack(cfg: dict):
    from doasido.reconstruction.adapters import foundation as fa
    m = cfg["models"]
    return dict(
        segmenter=fa.SegmentationAdapter(checkpoint=m["sam3_checkpoint"]),
        depth=fa.DepthAdapter(checkpoint=m["moge_checkpoint"]),
        hand_tracker=fa.HandTrackerAdapter(checkpoint=m["hawor_checkpoint"]),
        object_model=fa.ObjectModelAdapter(checkpoint=m["sam3d_checkpoint"]),
        point_tracker=fa.PointTrackerAdapter(checkpoint=m["bootstapir_checkpoint"]),
    )


def load_frames(video_path: str) -> list[np.ndarray]:
    import imageio.v3 as iio
    return [np.asarray(f) for f in iio.imiter(video_path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="run on synthetic data, no weights")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--video", default=None)
    ap.add_argument("--num-mock-frames", type=int, default=8)
    args = ap.parse_args()

    from doasido.reconstruction.pipeline import ReconstructionPipeline, ReconstructionConfig
    from doasido.retargeting.pipeline import RetargetingPipeline, RetargetingConfig
    from doasido.retargeting.sim import MockSim

    if args.mock:
        stack = build_mock_stack()
        frames = [np.zeros((120, 160, 3), np.uint8) for _ in range(args.num_mock_frames)]
        sim = MockSim()
        def solver(targets, q_init):
            return np.zeros(22), 0.0
    else:
        import yaml
        cfg = yaml.safe_load(open(args.config))
        stack = build_real_stack(cfg)
        frames = load_frames(args.video)
        # supply your MuJoCo Warp sim + mink solver here
        raise SystemExit(
            "Real run: construct MuJoCoWarpSim and MinkFingertipSolver for your "
            "robot MJCF, then remove this guard. See README 'Running for real'."
        )

    print(f"[1/3] reconstruction on {len(frames)} frames ...")
    recon_cfg = ReconstructionConfig()
    traj = ReconstructionPipeline(**stack, cfg=recon_cfg).run(frames)
    print(f"      -> 4D trajectory: {traj.num_frames} frames, "
          f"object mesh {traj.object_mesh.shape}")

    print("[2/3] retargeting ...")
    ret_cfg = RetargetingConfig()
    ret_cfg.mppi.num_samples = 64
    ret_cfg.mppi.max_iterations = 6
    robot_traj = RetargetingPipeline(sim, solver, ret_cfg).run(traj)
    print(f"      -> success={robot_traj.success} "
          f"pos_err={robot_traj.pos_error:.4f} m rot_err={robot_traj.rot_error:.4f} rad")

    print("[3/3] deployment alignment ...")
    from doasido.deployment.pipeline import apply_initial_alignment, DeploymentConfig
    dep_cfg = DeploymentConfig(initial_pose_xyzyaw=(0.4, 0.0, 0.1, 0.0))
    deployed = apply_initial_alignment(robot_traj, dep_cfg)
    print(f"      -> {len(deployed.hand_joint_targets)} commands ready at "
          f"{dep_cfg.control_hz} Hz (half speed)")
    print("done.")


if __name__ == "__main__":
    main()
