"""Tests for the parts of the paper that run without GPUs or model weights.

These exercise the novel algorithms directly and run the full reconstruction and
retargeting pipelines on mock adapters, proving the orchestration is correct end
to end. Run with: pytest -q
"""

import numpy as np

from doasido.utils import se3
from doasido.reconstruction import adaptive_guidance as ag
from doasido.reconstruction import pose_selection as ps
from doasido.reconstruction.guided_diffusion_tracker import _guided_step
from doasido.reconstruction import alignment as al
from doasido.retargeting import rewards as rew
from doasido.retargeting import mppi as mppi_mod
from doasido.retargeting import perturbation as pert


# ---- SE(3) ---------------------------------------------------------------------

def test_quat_matrix_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = se3.quat_normalize(rng.standard_normal(4))
        R = se3.quat_to_matrix(q)
        q2 = se3.matrix_to_quat(R)
        # q and -q are the same rotation
        assert np.allclose(q, q2, atol=1e-6) or np.allclose(q, -q2, atol=1e-6)


def test_geodesic_angle_identity_and_known():
    q = np.array([1.0, 0, 0, 0])
    assert se3.geodesic_angle(q, q) < 1e-9
    # 180 deg about x
    q180 = np.array([0.0, 1, 0, 0])
    assert abs(se3.geodesic_angle(q, q180) - np.pi) < 1e-6


def test_umeyama_recovers_rotation():
    rng = np.random.default_rng(1)
    pts = rng.standard_normal((10, 2))
    theta = 0.3
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rotated = pts @ R.T
    est, _ = se3.umeyama_2d(pts, rotated)
    assert abs(est - theta) < 1e-6


# ---- adaptive guidance ---------------------------------------------------------

def test_alpha_p_clamped_affine():
    cfg = ag.AdaptiveGuidanceConfig()
    assert ag.alpha_p_from_rotation(0.0, cfg) == cfg.alpha_max          # 0.7
    assert ag.alpha_p_from_rotation(100.0, cfg) == cfg.alpha_floor      # clamped to 0.1
    # monotonically decreasing before the clamp
    a1 = ag.alpha_p_from_rotation(1.0, cfg)
    a2 = ag.alpha_p_from_rotation(2.0, cfg)
    assert a1 > a2


def test_alpha_schedule_responds_to_rotation():
    from doasido.reconstruction.adapters.mocks import MockPointTracker
    masks = [np.ones((40, 40), bool) for _ in range(5)]
    cfg = ag.AdaptiveGuidanceConfig()
    rng = np.random.default_rng(0)
    fast = ag.compute_alpha_schedule(MockPointTracker(rotation_per_frame=0.4), masks, rng, cfg)
    rng = np.random.default_rng(0)
    slow = ag.compute_alpha_schedule(MockPointTracker(rotation_per_frame=0.01), masks, rng, cfg)
    # faster rotation -> weaker pose guidance (lower alpha_p) on later frames
    assert fast[1:].mean() < slow[1:].mean()


# ---- pose selection ------------------------------------------------------------

def test_se3_clustering_picks_consensus_mode():
    from doasido.types import Pose
    # 8 candidates clustered near origin (the mode) + 2 scattered outliers
    poses, masks = [], []
    H, W = 60, 60
    target = np.zeros((H, W), bool)
    target[25:35, 25:35] = True
    for i in range(8):
        poses.append(Pose(t=np.array([0.001 * i, 0, 0]), q=np.array([1.0, 0, 0, 0])))
        m = np.zeros((H, W), bool); m[25:35, 25:35] = True; masks.append(m)
    for j in range(2):
        poses.append(Pose(t=np.array([5.0 + j, 5.0, 5.0]), q=np.array([0.0, 1, 0, 0])))
        m = np.zeros((H, W), bool); m[0:5, 0:5] = True; masks.append(m)
    cfg = ps.SelectionConfig()
    chosen, idx = ps.select_pose(poses, np.stack(masks), target, cfg)
    assert idx < 8  # one of the consensus-mode candidates, not an outlier


# ---- guided diffusion blend ----------------------------------------------------

def test_guided_step_blends_toward_target():
    x = np.zeros(3)
    v = np.zeros(3)
    target = np.ones(3)
    eps = np.zeros(3)
    # at t_next=1, z_ref = target; with alpha=1 the step should equal target
    out = _guided_step(x, v, dt=1.0, t_next=1.0, eps=eps, target=target, alpha=1.0)
    assert np.allclose(out, target)
    # with alpha=0 it is the free update only
    out0 = _guided_step(x, v, dt=1.0, t_next=1.0, eps=eps, target=target, alpha=0.0)
    assert np.allclose(out0, x + v)


# ---- alignment -----------------------------------------------------------------

def test_translation_scale_least_squares():
    t_ray = np.array([0.0, 0.0, 1.0])
    c_mesh = np.zeros(3)
    obj_target = np.array([0.0, 0.0, 0.7])
    s = al.solve_translation_scale(t_ray, c_mesh, obj_target)
    assert abs(s - 0.7) < 1e-9


# ---- rewards -------------------------------------------------------------------

def test_transition_penalty_logic():
    cfg = rew.RewardConfig()
    # in-hand stage but no contact -> penalized
    assert rew.transition_penalty(True, False, False, cfg) == -cfg.transition_penalty_scale
    # in-hand stage with contact -> ok
    assert rew.transition_penalty(True, False, True, cfg) == 0.0
    # resting stage but floating -> penalized
    assert rew.transition_penalty(False, False, False, cfg) == -cfg.transition_penalty_scale


def test_tracking_reward_zero_at_perfect():
    cfg = rew.RewardConfig()
    q = np.array([1.0, 0, 0, 0])
    r = rew.tracking_reward(
        np.zeros(3), q, np.zeros(3), q,
        np.zeros(3), q, np.zeros(3), q,
        np.zeros(5), np.zeros(5), cfg,
    )
    assert abs(r) < 1e-9


# ---- MPPI ----------------------------------------------------------------------

def test_mppi_minimizes_quadratic():
    # reward = -||knots - target||^2; optimizer should move means toward target
    target = np.array([[1.0, -2.0], [0.5, 0.5]])

    def rollout_fn(knots):
        return -float(np.sum((knots - target) ** 2))

    cfg = mppi_mod.MPPIConfig(num_samples=256, max_iterations=20)
    rng = np.random.default_rng(0)
    mean = np.zeros((2, 2))
    out = mppi_mod.mppi_plan(mean, rollout_fn, cfg, rng)
    start_err = np.sum((mean - target) ** 2)
    end_err = np.sum((out - target) ** 2)
    assert end_err < start_err


def test_warmup_prepends_frames():
    ref = np.arange(12, dtype=float).reshape(6, 2)
    cfg = pert.WarmupConfig(num_warmup_steps=3)
    aug, H = pert.build_warmup_reference(ref, cfg)
    assert H == 3
    assert aug.shape[0] == 9
    assert np.allclose(aug[:3], ref[0])


# ---- full pipelines on mocks ---------------------------------------------------

def test_reconstruction_pipeline_runs_on_mocks():
    from doasido.reconstruction.adapters import mocks
    from doasido.reconstruction.pipeline import ReconstructionPipeline, ReconstructionConfig
    frames = [np.zeros((120, 160, 3), np.uint8) for _ in range(6)]
    cfg = ReconstructionConfig(tracker=None, selection=ps.SelectionConfig())
    cfg.tracker.num_candidates = 6
    cfg.tracker.num_euler_steps = 5
    pipe = ReconstructionPipeline(
        mocks.MockSegmentation(), mocks.MockDepth(), mocks.MockHandTracker(),
        mocks.MockObjectModel(), mocks.MockPointTracker(), cfg,
    )
    traj = pipe.run(frames)
    assert traj.num_frames == 6
    assert all(f.object_pose is not None for f in traj.frames)


def test_retargeting_pipeline_runs_on_mock_sim():
    from doasido.reconstruction.adapters import mocks
    from doasido.reconstruction.pipeline import ReconstructionPipeline, ReconstructionConfig
    from doasido.retargeting.pipeline import RetargetingPipeline, RetargetingConfig
    from doasido.retargeting.sim import MockSim

    frames = [np.zeros((120, 160, 3), np.uint8) for _ in range(5)]
    rcfg = ReconstructionConfig()
    rcfg.tracker.num_candidates = 5
    rcfg.tracker.num_euler_steps = 4
    recon = ReconstructionPipeline(
        mocks.MockSegmentation(), mocks.MockDepth(), mocks.MockHandTracker(),
        mocks.MockObjectModel(), mocks.MockPointTracker(), rcfg,
    ).run(frames)

    cfg = RetargetingConfig()
    cfg.mppi.num_samples = 32
    cfg.mppi.max_iterations = 4
    cfg.warmup.num_warmup_steps = 2

    def trivial_solver(targets, q_init):
        return np.zeros(cfg.n_hand_dof), 0.0

    out = RetargetingPipeline(MockSim(), trivial_solver, cfg).run(recon)
    assert out.hand_joint_targets.shape[1] == cfg.n_hand_dof
    assert np.isfinite(out.pos_error)


def test_data_filtering_playbook():
    from doasido.data.filtering import run_playbook, FilterConfig
    rng = np.random.default_rng(0)

    def good_clip():
        return {
            "hand_obj_contact": np.ones(30, bool),
            "obj_masks": [np.zeros((50, 50), bool) for _ in range(2)],
            "hand_masks": [np.zeros((50, 50), bool) for _ in range(2)],
            "h": 50, "w": 50,
            "hand_positions": np.cumsum(rng.standard_normal((30, 3)), axis=0),
            "bg_flow": 0.1, "mesh_failed": False,
        }
    # put a small interacting region away from the border for the good clip
    clips = []
    for _ in range(10):
        c = good_clip()
        for m in c["obj_masks"] + c["hand_masks"]:
            m[20:30, 20:30] = True
        clips.append(c)
    # add clearly-bad clips
    bad = good_clip(); bad["hand_obj_contact"] = np.zeros(30, bool); clips.append(bad)
    report = run_playbook(clips, FilterConfig())
    s = report.summary()
    assert s["total"] == 11
    assert s["survivors"] >= 1
