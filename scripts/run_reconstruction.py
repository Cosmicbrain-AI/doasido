#!/usr/bin/env python3
"""Run only the reconstruction stage (RGB video -> 4D hand-object trajectory).

    python scripts/run_reconstruction.py --mock
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--video", default=None)
    ap.add_argument("--num-mock-frames", type=int, default=8)
    args = ap.parse_args()

    from doasido.reconstruction.pipeline import ReconstructionPipeline, ReconstructionConfig
    if not args.mock:
        raise SystemExit("Real run needs installed foundation models; see README.")
    from doasido.reconstruction.adapters import mocks
    frames = [np.zeros((120, 160, 3), np.uint8) for _ in range(args.num_mock_frames)]
    traj = ReconstructionPipeline(
        mocks.MockSegmentation(), mocks.MockDepth(), mocks.MockHandTracker(),
        mocks.MockObjectModel(), mocks.MockPointTracker(), ReconstructionConfig(),
    ).run(frames)
    print(f"4D trajectory: {traj.num_frames} frames, object mesh {traj.object_mesh.shape}")
    for f in traj.frames[:3]:
        print(f"  frame {f.frame_index}: obj_pos={f.object_pose.t.round(3)}")


if __name__ == "__main__":
    main()
