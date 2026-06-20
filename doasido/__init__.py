"""DO AS I DO: a from-the-paper reproduction scaffold.

Reconstruct and retarget everyday monocular RGB human videos onto dexterous
robot hands. Three stages:

    reconstruction -> retargeting -> deployment

The novel algorithms from the paper are implemented here directly. Foundation
models (SAM 3, SAM 3D, MoGe, HaWoR, BootsTAPIR, GeoCalib, MuJoCo Warp, mink) are
injected as adapters you install separately. See README for status and setup.
"""

__version__ = "0.1.0"
