# Assets

Place your robot model and object meshes here. Nothing in this folder is
bundled, since these are specific to your hardware.

Expected by `configs/default.yaml`:

- `sharpa_ur3e_bimanual.xml` : MuJoCo MJCF of your arm + hand setup
  (UR3e arms + Sharpa Wave hands in the paper). Object collision meshes
  should be convex-decomposed with CoACD and dilated by 2 mm (Appendix B).

You can point the config at any path, so these files can also live outside
the repo if you prefer to keep large binaries out of git.
