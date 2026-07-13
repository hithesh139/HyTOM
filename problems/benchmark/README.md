# Benchmark Problems

This directory is intended for standard benchmark problem definitions (e.g., MBB beam, Cantilever, L-bracket) used for verifying the topology optimization algorithms.

To add a new problem:
1. Create a `.yaml` file in this directory.
2. Define the domain parameters (`lx`, `ly`, `lz`, `nx`, `ny`, `nz`).
3. Define the loading and boundary conditions.
4. The config loader will automatically discover and load these defaults.
