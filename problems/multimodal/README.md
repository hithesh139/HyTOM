# Multimodal Problems

This directory is intended for problem definitions involving multimodal loading scenarios, such as combined axial, bending, and twisting loads.

To add a new problem:
1. Create a `.yaml` file in this directory.
2. Specify the loading magnitudes (`load_mag`, `load_disp`) and geometric targets (`bending_y`, `twist_rad`).
3. Ensure the problem type is set to `MULTIMODAL` in the YAML config.
