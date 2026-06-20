"""Deployment stage: robot controls -> validated real-world rollout."""
from .pipeline import DeploymentConfig, apply_initial_alignment, stream_commands  # noqa: F401
