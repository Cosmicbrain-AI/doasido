#!/usr/bin/env python3
"""Run only the retargeting stage (4D trajectory -> robot controls) on a mock sim.

    python scripts/run_retargeting.py --mock
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    if not args.mock:
        raise SystemExit("Real run needs MuJoCo Warp + your robot MJCF; see README.")

    from doasido.reconstruction.adapters import mocks
    from doasido.reconstruction.pipeline import ReconstructionPipeline, ReconstructionConfig
    from doasido.retargeting.pipeline import RetargetingPipeline, RetargetingConfig
    from doasido.retargeting.sim import MockSim

    frames = [np.zeros((120, 160, 3), np.uint8) for _ in range(6)]
    traj = ReconstructionPipeline(
        mocks.MockSegmentation(), mocks.MockDepth(), mocks.MockHandTracker(),
        mocks.MockObjectModel(), mocks.MockPointTracker(), ReconstructionConfig(),
    ).run(frames)

    cfg = RetargetingConfig()
    cfg.mppi.num_samples = 64
    cfg.mppi.max_iterations = 8

    def solver(targets, q_init):
        return np.zeros(cfg.n_hand_dof), 0.0

    out = RetargetingPipeline(MockSim(), solver, cfg).run(traj)
    print(f"success={out.success} pos_err={out.pos_error:.4f} m rot_err={out.rot_error:.4f} rad")
    print(f"hand_joint_targets: {out.hand_joint_targets.shape}")


if __name__ == "__main__":
    main()
