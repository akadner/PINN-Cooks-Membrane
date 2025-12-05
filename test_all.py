"""
test_all.py

Quick sanity checks for:
- FEM reference loader
- Geometry (Cook's membrane)
- DomainSampler interior collocation points
- Boundary sampling
- Coordinate transform (if defined)
"""

import os
from pathlib import Path

import numpy as np
import torch

# === Adjust these imports if your file names differ ===
from config.config import GeometryConfig  # and ReferenceConfig if you have it
from data.reference import ReferenceDataLoader
from data.geometry import QuadrilateralDomain
from data.sampling import DomainSampler  # or from data.sample import DomainSampler


# Optional: set to False if you don't have matplotlib installed
ENABLE_PLOTS = True
if ENABLE_PLOTS:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not found, disabling plots.")
        ENABLE_PLOTS = False


def test_fem_loader(device: torch.device):
    print("\n=== Test 1: FEM Reference Loader ===")
    # If you moved filenames into a ReferenceConfig, you can import & use that here instead.
    fem_dir = "."
    coords_file = "coords_CPE4H_16.txt"
    disp_file = "u_CPE4H_16.txt"

    loader = ReferenceDataLoader(fem_dir=fem_dir, device=device)

    try:
        x_fem, y_fem, u_x_fem, u_y_fem = loader.load_fem_data(
            coords_file=coords_file,
            disp_file=disp_file,
            scale=1.0,
        )
    except Exception as e:
        print(f"❌ FEM load failed: {e}")
        return

    print(f"x_fem shape: {x_fem.shape}")
    print(f"y_fem shape: {y_fem.shape}")
    print(f"u_x_fem shape: {u_x_fem.shape}")
    print(f"u_y_fem shape: {u_y_fem.shape}")

    print("First 5 FEM points (x, y, u_x, u_y):")
    for i in range(min(5, x_fem.shape[0])):
        print(
            f"({x_fem[i,0].item():8.4f}, {y_fem[i,0].item():8.4f})  ->  "
            f"({u_x_fem[i,0].item():8.4e}, {u_y_fem[i,0].item():8.4e})"
        )


def test_geometry_and_boundaries(device: torch.device):
    print("\n=== Test 2: Geometry + Boundary Sampling ===")

    # GeometryConfig holds the Cook's membrane corner coordinates and BC curves
    geom_cfg = GeometryConfig()

    # QuadrilateralDomain is your geometry helper (if you're using it)
    try:
        domain = QuadrilateralDomain(geometry=geom_cfg, device=device)
        print("QuadrilateralDomain initialized.")
        print(f"x_min = {domain.x_min}, x_max = {domain.x_max}")
    except Exception as e:
        domain = None
        print(f"Warning: Could not initialize QuadrilateralDomain: {e}")

    # DomainSampler uses geometry config/domain
    try:
        sampler = DomainSampler(geometry=geom_cfg, device=device)
    except TypeError:
        # If your DomainSampler expects a domain instead of a config, try this:
        sampler = DomainSampler(geometry=domain, device=device)

    # Sample boundary points
    try:
        boundaries = sampler.sample_boundary(n_points_per_edge=10, device=device)
    except Exception as e:
        print(f"❌ Boundary sampling failed: {e}")
        return

    for name, pts in boundaries.items():
        print(f"Boundary '{name}': shape {pts.shape}")
        print(pts[:3].detach().cpu().numpy())

    if ENABLE_PLOTS:
        # Simple plot of the boundary shape
        plt.figure()
        for name, pts in boundaries.items():
            pts_np = pts.detach().cpu().numpy()
            plt.plot(pts_np[:, 0], pts_np[:, 1], "o-", label=name)
        plt.title("Cook's Membrane Boundary Points")
        plt.axis("equal")
        plt.legend()
        plt.tight_layout()
        plt.show()


def test_interior_collocation(device: torch.device):
    print("\n=== Test 3: Interior Collocation Sampling ===")

    geom_cfg = GeometryConfig()
    try:
        sampler = DomainSampler(geometry=geom_cfg, device=device)
    except TypeError:
        sampler = DomainSampler(geometry=QuadrilateralDomain(), device=device)

    try:
        x_phys, x_trans = sampler.sample_collocation_points(n_points=2000)
    except Exception as e:
        print(f"❌ sample_collocation_points failed: {e}")
        return

    print(f"x_phys shape:    {x_phys.shape}")
    print(f"x_trans shape:   {x_trans.shape}")

    print("First 5 physical points:")
    print(x_phys[:5].detach().cpu().numpy())

    print("First 5 transformed points:")
    print(x_trans[:5].detach().cpu().numpy())

    if ENABLE_PLOTS:
        # Plot physical collocation points in Cook's membrane domain
        pts = x_phys.detach().cpu().numpy()
        plt.figure()
        plt.scatter(pts[:, 0], pts[:, 1], s=2)
        plt.title("Interior Collocation Points (Physical Coordinates)")
        plt.axis("equal")
        plt.tight_layout()
        plt.show()


def test_autograd_dummy_model(device: torch.device):
    print("\n=== Test 4: Autograd Sanity Check (Dummy Model) ===")

    # Dummy tiny model: input (x', y') -> scalar u
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 1),
    ).to(device)

    geom_cfg = GeometryConfig()
    try:
        sampler = DomainSampler(geometry=geom_cfg, device=device)
    except TypeError:
        sampler = DomainSampler(geometry=QuadrilateralDomain(), device=device)

    x_phys, x_trans = sampler.sample_collocation_points(n_points=32)

    # Ensure requires_grad on transformed coords for PINN-style gradients
    x_trans = x_trans.clone().detach().requires_grad_(True)

    u_pred = model(x_trans)  # shape (N, 1)
    loss = u_pred.sum()

    try:
        # Gradient of loss wrt transformed coord
        grads = torch.autograd.grad(
            outputs=loss,
            inputs=x_trans,
            create_graph=True,
        )[0]
    except Exception as e:
        print(f"❌ Autograd failed: {e}")
        return

    print(f"u_pred shape: {u_pred.shape}")
    print(f"grads shape:  {grads.shape}")
    print("First 5 grad rows:")
    print(grads[:5].detach().cpu().numpy())


def main():
    print("=== Running basic sanity tests for alice_membrane project ===")
    print("Working directory:", os.getcwd())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Make paths relative to this file's location (project root)
    os.chdir(Path(__file__).parent)

    test_fem_loader(device)
    test_geometry_and_boundaries(device)
    test_interior_collocation(device)
    test_autograd_dummy_model(device)

    print("\n✅ All tests finished (check outputs above for any ❌ errors).")


if __name__ == "__main__":
    main()
