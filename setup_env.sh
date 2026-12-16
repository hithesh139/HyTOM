#!/bin/bash

# HyTOM Environment Setup Script
# Use this script to initialize the Conda environment on HPC or local systems.

set -e

ENV_NAME="HyTOM"

echo "--- HyTOM Environment Setup ---"

# Step 1: Check for Conda
if ! command -v conda &> /dev/null; then
    echo "Error: conda not found. Please install Miniconda or Anaconda."
    exit 1
fi

# Step 2: Create Conda Environment (if not exists)
if ! conda info --envs | grep -q "$ENV_NAME"; then
    echo "Creating conda environment '$ENV_NAME' with Python 3.11..."
    conda create -n "$ENV_NAME" python=3.11 -y
else
    echo "Conda environment '$ENV_NAME' already exists."
fi

# Step 3: Initialize shell for conda (optional but helpful for scripts)
# eval "$(conda shell.bash hook)"

# Step 4: Activate Environment Instructions
echo "Activating '$ENV_NAME' environment..."
# Note: Scripts cannot easily 'activate' for the parent shell.
# We suggest using 'conda run' or providing activation instructions.

# Step 5: Install HyTOM in editable mode with all dependencies
EXTRAS="viz,amg,dev,docs"
if command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA GPU detected: adding the CUDA extra."
    EXTRAS="cuda,$EXTRAS"
else
    echo "No NVIDIA GPU detected: installing CPU-only JAX."
fi
echo "Installing HyTOM in editable mode [$EXTRAS]..."
conda run -n "$ENV_NAME" pip install --upgrade pip
conda run -n "$ENV_NAME" pip install -e ".[$EXTRAS]"

# Step 6: Verify JAX installation
echo "Verifying JAX installation..."
conda run -n "$ENV_NAME" python -c "import jax; print(f'JAX Version: {jax.__version__}'); print(f'Devices: {jax.devices()}')"

echo "Setup complete!"
echo "To activate the environment: conda activate $ENV_NAME"
