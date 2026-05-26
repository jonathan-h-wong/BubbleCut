"""
profile_ngp.py

Train a tiny-cuda-nn NetworkWithInputEncoding on a synthetic 3D xyz -> RGB volume.
Saves the trained weights to weights/ngp_3d_color.pth for use in C++ inference profiling.

Network: HashGrid encoding + FullyFusedMLP
Input : 3D position (x, y, z) in [0, 1]
Output: 3D color   (r, g, b) in [0, 1]

Usage:
    python src/profile_ngp.py
"""

import json
import math
import os

import torch
import torch.nn as nn
import tinycudann as tcnn

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Network / encoding config (NGP-style HashGrid + FullyFusedMLP)
NETWORK_CONFIG = {
    "encoding": {
        "otype": "HashGrid",
        "n_levels": 16,
        "n_features_per_level": 2,
        "log2_hashmap_size": 19,
        "base_resolution": 16,
        "per_level_scale": 1.4472,   # 2^(1/4) ≈ matches instant-ngp defaults
    },
    "network": {
        "otype": "FullyFusedMLP",
        "activation": "ReLU",
        "output_activation": "Sigmoid",  # clamp output to [0,1] for RGB
        "n_neurons": 64,
        "n_hidden_layers": 2,
    },
}

N_INPUT_DIMS  = 3   # xyz
N_OUTPUT_DIMS = 3   # rgb

# Training hyperparameters
BATCH_SIZE      = 1 << 18   # 262 144  (must be multiple of tcnn::BATCH_SIZE_GRANULARITY)
N_TRAIN_STEPS   = 1000
LEARNING_RATE   = 1e-2

# Volume resolution used to build the dummy color field
VOLUME_RES = 64   # 64^3 voxels

# Where to store the weights
WEIGHTS_DIR  = os.path.join(os.path.dirname(__file__), "..", "weights")
WEIGHTS_FILE = os.path.join(WEIGHTS_DIR, "ngp_3d_color.pth")
CONFIG_FILE  = os.path.join(WEIGHTS_DIR, "ngp_3d_color_config.json")

# ---------------------------------------------------------------------------
# Synthetic 3D color field
# ---------------------------------------------------------------------------

def make_volume_colors(res: int, device: torch.device) -> torch.Tensor:
    """
    Build a simple procedural RGB color field on a res^3 grid.
    Color = sin-based pattern so the network has something non-trivial to fit.
    Returns float32 tensor of shape (res^3, 3) with values in [0, 1].
    """
    lin = torch.linspace(0.0, 1.0, res, device=device)
    zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")  # each (res,res,res)

    # Simple smooth pattern: RGB channels driven by different spatial frequencies
    r = 0.5 + 0.5 * torch.sin(2 * math.pi * xx * 3.0)
    g = 0.5 + 0.5 * torch.sin(2 * math.pi * yy * 5.0 + 1.0)
    b = 0.5 + 0.5 * torch.sin(2 * math.pi * zz * 4.0 + 2.0)

    colors = torch.stack([r, g, b], dim=-1).reshape(-1, 3)  # (res^3, 3)
    return colors.float()


def make_volume_positions(res: int, device: torch.device) -> torch.Tensor:
    """
    Corresponding (x, y, z) coordinates in [0, 1] for every voxel.
    Returns float32 tensor of shape (res^3, 3).
    """
    lin = torch.linspace(0.0, 1.0, res, device=device)
    zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")
    positions = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
    return positions.float()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("tiny-cuda-nn requires a CUDA GPU. No CUDA device found.")

    print(f"Device : {torch.cuda.get_device_name(0)}")
    print(f"Batch  : {BATCH_SIZE:,}   Steps: {N_TRAIN_STEPS}")

    # Build model
    model = tcnn.NetworkWithInputEncoding(
        n_input_dims=N_INPUT_DIMS,
        n_output_dims=N_OUTPUT_DIMS,
        encoding_config=NETWORK_CONFIG["encoding"],
        network_config=NETWORK_CONFIG["network"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=1e-15)
    loss_fn   = nn.MSELoss()

    # Pre-compute the entire volume on GPU so sampling is cheap
    all_pos    = make_volume_positions(VOLUME_RES, device)   # (N, 3)
    all_colors = make_volume_colors(VOLUME_RES, device)      # (N, 3)
    n_voxels   = all_pos.shape[0]
    print(f"Volume : {VOLUME_RES}^3 = {n_voxels:,} voxels")

    print("\nTraining …")
    for step in range(1, N_TRAIN_STEPS + 1):
        # Random batch sampled with replacement from the volume
        idx = torch.randint(0, n_voxels, (BATCH_SIZE,), device=device)
        batch_pos    = all_pos[idx]      # (B, 3)  float32
        batch_target = all_colors[idx]   # (B, 3)  float32

        optimizer.zero_grad()
        pred = model(batch_pos)          # (B, 3)  – NetworkWithInputEncoding uses half internally
        loss = loss_fn(pred.float(), batch_target)
        loss.backward()
        optimizer.step()

        if step % 100 == 0 or step == 1:
            print(f"  step {step:5d}/{N_TRAIN_STEPS}  loss={loss.item():.6f}")

    # -----------------------------------------------------------------------
    # Save weights
    # -----------------------------------------------------------------------
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    # Save PyTorch state dict (compatible with tcnn model loading)
    torch.save(
        {
            "state_dict"  : model.state_dict(),
            "config"      : NETWORK_CONFIG,
            "n_input_dims": N_INPUT_DIMS,
            "n_output_dims": N_OUTPUT_DIMS,
        },
        WEIGHTS_FILE,
    )

    # Also dump the network config as JSON for the C++ loader
    with open(CONFIG_FILE, "w") as f:
        json.dump(NETWORK_CONFIG, f, indent=2)

    print(f"\nWeights saved → {os.path.abspath(WEIGHTS_FILE)}")
    print(f"Config  saved → {os.path.abspath(CONFIG_FILE)}")
    print("\nDone.")


if __name__ == "__main__":
    train()
