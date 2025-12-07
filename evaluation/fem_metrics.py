"""
FEM reference comparison and error metrics

Compares PINN predictions with FEM reference data and computes:
- L2 norm error
- Relative L2 error
- Tip displacement (for Richardson extrapolation comparison)
"""

import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional


def load_fem_data(coords_file: str, disp_file: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load FEM reference data from text files.

    Args:
        coords_file: Path to coordinates file (N, 2) [x, y]
        disp_file: Path to displacements file (N, 2) [u_x, u_y]

    Returns:
        coords: (N, 2) array of coordinates
        displacements: (N, 2) array of displacements
    """
    # Add delimiter=',' to handle CSV format
    coords = np.loadtxt(coords_file, delimiter=',')
    displacements = np.loadtxt(disp_file, delimiter=',')

    print(f"Loaded FEM data:")
    print(f"  Coordinates: {coords.shape} from {Path(coords_file).name}")
    print(f"  Displacements: {displacements.shape} from {Path(disp_file).name}")

    return coords, displacements


def compute_l2_error(prediction: torch.Tensor, reference: torch.Tensor) -> float:
    """
    Compute L2 norm of error

    Args:
        prediction: Predicted displacements (N, 2)
        reference: Reference displacements (N, 2)

    Returns:
        L2 error
    """
    error = prediction - reference
    l2_error = torch.sqrt(torch.sum(error**2)).item()
    return l2_error


def compute_relative_l2_error(prediction: torch.Tensor, reference: torch.Tensor) -> float:
    """
    Compute relative L2 error

    Args:
        prediction: Predicted displacements (N, 2)
        reference: Reference displacements (N, 2)

    Returns:
        Relative L2 error (percentage if multiplied by 100)
    """
    error_norm = torch.norm(prediction - reference)
    reference_norm = torch.norm(reference)
    relative_error = (error_norm / reference_norm).item()
    return relative_error


def compute_tip_displacement(
    model,
    geometry,
    sampler,
    device: str = 'cpu',
    n_points: int = 10
) -> Tuple[float, float]:
    """Compute tip displacement at right edge center."""

    # Tip location in physical space
    x_tip_phys = geometry.x_max  # 48.0
    y_center = (geometry.geometry.lower_right[1] +
                geometry.geometry.upper_right[1]) / 2.0
    y_samples = np.linspace(y_center - 2.0, y_center + 2.0, n_points)
    x_samples = np.full_like(y_samples, x_tip_phys)

    # Create physical coordinate tensor
    coords_phys = torch.tensor(
        np.stack([x_samples, y_samples], axis=1),
        dtype=torch.float32
    )

    # Transform to normalized coordinates
    coords_norm = sampler.x_transform(coords_phys.to(device))

    # Predict displacement
    model.eval()
    with torch.no_grad():
        u_pred = model(coords_norm)

    u_x_tip = u_pred[:, 0].mean().item()
    u_y_tip = u_pred[:, 1].mean().item()
    u_mag_tip = np.sqrt(u_x_tip**2 + u_y_tip**2)

    return u_y_tip, u_mag_tip


def evaluate_fem_comparison(
    model,
    coords_fem: torch.Tensor,
    disp_fem: torch.Tensor,
    geometry,
    sampler,
    device: str = 'cpu',
    richardson_value: float = 16.43258437
) -> Dict[str, float]:
    """
    Complete FEM comparison evaluation.

    Args:
        model: Trained PINN model
        coords_fem: FEM coordinates (N, 2)
        disp_fem: FEM displacements (N, 2)
        geometry: QuadrilateralDomain
        sampler: DomainSampler (for x_transform)
        device: Device for computation
        richardson_value: Richardson extrapolation reference value

    Returns:
        Dictionary with all metrics
    """
    # Ensure tensors are on correct device
    coords_fem = coords_fem.to(device)
    disp_fem = disp_fem.to(device)

    # Predict on FEM points
    model.eval()
    with torch.no_grad():
        u_pred = model(coords_fem)

    # Compute errors
    l2_error = compute_l2_error(u_pred, disp_fem)
    rel_l2_error = compute_relative_l2_error(u_pred, disp_fem)

    # Compute tip displacement
    u_y_tip, u_mag_tip = compute_tip_displacement(
        model, geometry, sampler, device  
    )

    # Richardson extrapolation comparison
    tip_error_abs = abs(u_y_tip - richardson_value)
    tip_error_rel = (tip_error_abs / richardson_value) * 100

    metrics = {
        'l2_error': l2_error,
        'relative_l2_error': rel_l2_error,
        'relative_l2_error_percent': rel_l2_error * 100,
        'tip_displacement_y': u_y_tip,
        'tip_displacement_magnitude': u_mag_tip,
        'richardson_reference': richardson_value,
        'tip_error_absolute': tip_error_abs,
        'tip_error_percent': tip_error_rel,
    }

    return metrics


def print_metrics(metrics: Dict[str, float]):
    """Pretty print evaluation metrics."""
    print("\n" + "="*70)
    print("FEM COMPARISON METRICS")
    print("="*70)

    print("\nGlobal Errors:")
    print(f"  L2 Error:          {metrics['l2_error']:.6e}")
    print(f"  Relative L2 Error: {metrics['relative_l2_error']:.6e} ({metrics['relative_l2_error_percent']:.2f}%)")

    print("\nTip Displacement (y-component):")
    print(f"  PINN Prediction:      {metrics['tip_displacement_y']:.8f}")
    print(f"  Richardson Reference: {metrics['richardson_reference']:.8f}")
    print(f"  Absolute Error:       {metrics['tip_error_absolute']:.6e}")
    print(f"  Relative Error:       {metrics['tip_error_percent']:.2f}%")

    print("\nTip Displacement Magnitude:")
    print(f"  |u_tip|:              {metrics['tip_displacement_magnitude']:.8f}")

    print("="*70 + "\n")


def save_metrics(metrics: Dict[str, float], filepath: str):
    """Save metrics to JSON file."""
    import json
    from pathlib import Path

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)

    print(f"Metrics saved to {filepath}")
