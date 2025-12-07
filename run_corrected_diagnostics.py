"""
CORRECTED: Diagnostic Test Suite Using Fixed Components

This script runs the same diagnostic tests but with corrected implementations.

Usage:
    python run_corrected_diagnostics.py --test all
    python run_corrected_diagnostics.py --test physics
    python run_corrected_diagnostics.py --test bc_sanity --model_path results_corrected/model_final.pth
"""

import argparse
from pathlib import Path
import torch
import numpy as np
import sys

# Import corrected modules
sys.path.insert(0, str(Path(__file__).parent))

from config.config import Config
from core import PINN
from core.loss_corrected import Elasticity2DLoss
from data import QuadrilateralDomain
from data.sampling_corrected import DomainSampler
from training.trainer_corrected import Trainer
from evaluation import evaluate_fem_comparison, print_metrics, load_fem_data
from utils import set_seed, get_device


def test_physics_only(output_dir="test_physics_corrected"):
    """
    CORRECTED: Physics-only training with fixed implementation.

    Expected results:
    - Tip displacement: 14-18 (NOT negative!)
    - Tip error: < 20%
    - PDE loss: < 1e-3
    - BC loss: < 1e-2
    - Smooth loss curves
    """
    print("\n" + "="*70)
    print("TEST: PHYSICS-ONLY TRAINING (CORRECTED)")
    print("="*70)

    set_seed(42)
    device = get_device()

    # Configuration with physics losses only
    config = Config()
    config.training.epochs = 3000
    config.training.w_equation = 1.0      # CORRECTED: was 10.0
    config.training.w_boundary = 50.0     # Increased from 10.0 to drive BC loss lower
    config.training.w_data = 0.0
    config.training.use_fem_pretraining = False  # No FEM
    config.training.resample_every = 500  # CORRECTED: was 100

    # Output
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("\nConfiguration:")
    print(f"  Epochs: {config.training.epochs}")
    print(f"  Loss weights: PDE={config.training.w_equation}, "
          f"BC={config.training.w_boundary}, FEM={config.training.w_data}")
    print(f"  FEM pretraining: {config.training.use_fem_pretraining}")

    # Initialize with CORRECTED components
    # CRITICAL FIX: Disable network normalization since sampler already normalizes coords
    model = PINN(config.network, use_normalization=False).to(device)
    geometry = QuadrilateralDomain(geometry=config.geometry, device=device)
    sampler = DomainSampler(geometry, device=device)  # CORRECTED sampler
    loss_computer = Elasticity2DLoss(config)  # CORRECTED loss

    # Train with CORRECTED trainer
    trainer = Trainer(model, loss_computer, sampler, config, device=device)
    history = trainer.train()

    # Evaluate
    coords_file = Path(config.reference.fem_dir) / config.reference.coords_file
    disp_file = Path(config.reference.fem_dir) / config.reference.disp_file

    coords_fem, disp_fem = load_fem_data(str(coords_file), str(disp_file))

    coords_fem_phys = torch.tensor(coords_fem, dtype=torch.float32)
    disp_fem_phys = torch.tensor(disp_fem, dtype=torch.float32)
    coords_fem_norm = sampler.x_transform(coords_fem_phys.to(device))

    metrics = evaluate_fem_comparison(
        model, coords_fem_norm, disp_fem_phys.to(device),
        geometry, sampler, device
    )

    print_metrics(metrics)

    # Save
    torch.save(model.state_dict(), output_dir / "model_physics_corrected.pth")
    torch.save(history, output_dir / "history_physics_corrected.pt")

    # Success criteria
    print("\n" + "="*70)
    print("SUCCESS CRITERIA:")
    print("="*70)

    tip_pass = metrics['tip_error_percent'] < 20.0
    pde_pass = history['equation'][-1] < 1e-3
    bc_pass = history['boundary'][-1] < 1e-2

    print(f"[OK] Tip error < 20%:                {metrics['tip_error_percent']:.2f}% "
          f"{'PASS [OK]' if tip_pass else 'FAIL [FAIL]'}")
    print(f"[OK] Tip displacement positive:      {metrics['tip_displacement_y']:.2f} "
          f"{'PASS [OK]' if metrics['tip_displacement_y'] > 0 else 'FAIL [FAIL]'}")
    print(f"[OK] PDE loss < 1e-3:                {history['equation'][-1]:.6e} "
          f"{'PASS [OK]' if pde_pass else 'FAIL [FAIL]'}")
    print(f"[OK] BC loss < 1e-2:                 {history['boundary'][-1]:.6e} "
          f"{'PASS [OK]' if bc_pass else 'FAIL [FAIL]'}")

    # Check for oscillations
    total_loss = np.array(history['total'])
    oscillation_metric = np.std(np.diff(total_loss[-500:])) / np.mean(total_loss[-500:])
    osc_pass = oscillation_metric < 0.1
    print(f"[OK] Low oscillations (metric < 0.1): {oscillation_metric:.4f} "
          f"{'PASS [OK]' if osc_pass else 'FAIL [FAIL]'}")

    all_pass = tip_pass and pde_pass and bc_pass and osc_pass
    print("\n" + "="*70)
    if all_pass:
        print("OVERALL: ALL TESTS PASSED [OK][OK][OK]")
    else:
        print("OVERALL: SOME TESTS FAILED")
    print("="*70)

    return metrics, history


def test_bc_sanity(model_path=None):
    """
    CORRECTED: Boundary condition sanity check with fixed implementation.

    Expected results:
    - Dirichlet BC: |u| < 1e-3 (NOT ~2.0!)
    - Neumann BC: t_y ~ 6.25 (NOT ~0.02!)
    """
    print("\n" + "="*70)
    print("TEST: BOUNDARY CONDITION SANITY CHECK (CORRECTED)")
    print("="*70)

    device = get_device()
    config = Config()

    # Load trained model or use random initialization
    # CRITICAL FIX: Disable network normalization since sampler already normalizes coords
    model = PINN(config.network, use_normalization=False).to(device)
    if model_path and Path(model_path).exists():
        model.load_state_dict(torch.load(model_path))
        print(f"[OK] Loaded model from {model_path}")
    else:
        print("[WARN] Using randomly initialized model")

    # CORRECTED components
    geometry = QuadrilateralDomain(geometry=config.geometry, device=device)
    sampler = DomainSampler(geometry, device=device)  # CORRECTED
    loss_computer = Elasticity2DLoss(config)  # CORRECTED

    # Sample boundary points (CORRECTED: returns normalized coords)
    boundary_points = sampler.sample_boundary(200)

    # ========== Test Dirichlet BC (left edge) ==========
    print("\n--- Dirichlet BC (Left Edge) ---")
    x_left_norm = boundary_points['left']

    model.eval()
    with torch.no_grad():
        u_left = model(x_left_norm)

    print(f"Displacement at left edge (should be ~0):")
    print(f"  u_x: mean={u_left[:, 0].mean():.6e}, max={u_left[:, 0].abs().max():.6e}")
    print(f"  u_y: mean={u_left[:, 1].mean():.6e}, max={u_left[:, 1].abs().max():.6e}")
    print(f"  |u|: mean={u_left.norm(dim=1).mean():.6e}, max={u_left.norm(dim=1).max():.6e}")

    dirichlet_satisfied = u_left.norm(dim=1).max().item() < 1e-3

    # ========== Test Neumann BC (right edge) ==========
    print("\n--- Neumann BC (Right Edge) ---")
    x_right_norm = boundary_points['right']

    x_right_norm.requires_grad_(True)
    u_right = model(x_right_norm)

    # Compute stresses (CORRECTED)
    grads = loss_computer.compute_gradients(u_right, x_right_norm)

    sigma_xx = grads['sigma_xx']
    sigma_yy = grads['sigma_yy']
    sigma_xy = grads['sigma_xy']

    # CORRECTED: Get proper outward normal
    normal_right = sampler.get_boundary_normals('right', 200)
    n_x = normal_right[:, 0:1]
    n_y = normal_right[:, 1:2]

    # CORRECTED: Traction t = σ · n
    t_x = sigma_xx * n_x + sigma_xy * n_y
    t_y = sigma_xy * n_x + sigma_yy * n_y

    print(f"Traction at right edge (should be [0, 6.25]):")
    print(f"  t_x: mean={t_x.mean():.4f}, std={t_x.std():.4f} (should be ~0)")
    print(f"  t_y: mean={t_y.mean():.4f}, std={t_y.std():.4f} (should be ~6.25)")

    neumann_satisfied = (abs(t_x.mean().item()) < 1.0 and
                        abs(t_y.mean().item() - 6.25) < 2.0)

    # ========== Test Free Boundaries ==========
    print("\n--- Free Boundaries (Top/Bottom) ---")

    # Top edge
    x_top_norm = boundary_points['top']
    x_top_norm.requires_grad_(True)
    u_top = model(x_top_norm)
    grads_top = loss_computer.compute_gradients(u_top, x_top_norm)

    normal_top = sampler.get_boundary_normals('top', 200)
    n_x_top = normal_top[:, 0:1]
    n_y_top = normal_top[:, 1:2]

    t_x_top = grads_top['sigma_xx'] * n_x_top + grads_top['sigma_xy'] * n_y_top
    t_y_top = grads_top['sigma_xy'] * n_x_top + grads_top['sigma_yy'] * n_y_top

    print(f"Traction at top edge (should be [0, 0]):")
    print(f"  t_x: mean={t_x_top.mean():.4f}, std={t_x_top.std():.4f}")
    print(f"  t_y: mean={t_y_top.mean():.4f}, std={t_y_top.std():.4f}")

    # Success criteria
    print("\n" + "="*70)
    print("SUCCESS CRITERIA:")
    print("="*70)
    print(f"[OK] Dirichlet satisfied (|u| < 1e-3): {'PASS [OK]' if dirichlet_satisfied else 'FAIL [FAIL]'}")
    print(f"[OK] Neumann satisfied (t_y ~ 6.25):   {'PASS [OK]' if neumann_satisfied else 'FAIL [FAIL]'}")

    return dirichlet_satisfied and neumann_satisfied


def test_supervised_learning(output_dir="test_supervised_corrected"):
    """
    CORRECTED: Pure supervised learning test (should still work perfectly).
    """
    print("\n" + "="*70)
    print("TEST: PURE SUPERVISED LEARNING (CORRECTED)")
    print("="*70)

    set_seed(42)
    device = get_device()

    # Configuration with ONLY FEM loss
    config = Config()
    config.training.epochs = 2000
    config.training.w_equation = 0.0
    config.training.w_boundary = 0.0
    config.training.w_data = 1.0
    config.training.use_fem_pretraining = True  # CRITICAL: Need to load FEM data!

    # Output
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("\nConfiguration:")
    print(f"  Epochs: {config.training.epochs}")
    print(f"  Loss weights: PDE={config.training.w_equation}, "
          f"BC={config.training.w_boundary}, FEM={config.training.w_data}")

    # Initialize with CORRECTED components
    # CRITICAL FIX: Disable network normalization since sampler already normalizes coords
    model = PINN(config.network, use_normalization=False).to(device)
    geometry = QuadrilateralDomain(geometry=config.geometry, device=device)
    sampler = DomainSampler(geometry, device=device)
    loss_computer = Elasticity2DLoss(config)

    # Train
    trainer = Trainer(model, loss_computer, sampler, config, device=device)
    history = trainer.train()

    # Evaluate
    coords_file = Path(config.reference.fem_dir) / config.reference.coords_file
    disp_file = Path(config.reference.fem_dir) / config.reference.disp_file

    coords_fem, disp_fem = load_fem_data(str(coords_file), str(disp_file))

    coords_fem_phys = torch.tensor(coords_fem, dtype=torch.float32)
    disp_fem_phys = torch.tensor(disp_fem, dtype=torch.float32)
    coords_fem_norm = sampler.x_transform(coords_fem_phys.to(device))

    metrics = evaluate_fem_comparison(
        model, coords_fem_norm, disp_fem_phys.to(device),
        geometry, sampler, device
    )

    print_metrics(metrics)

    # Save
    torch.save(model.state_dict(), output_dir / "model_supervised_corrected.pth")
    torch.save(history, output_dir / "history_supervised_corrected.pt")

    # Success criteria
    print("\n" + "="*70)
    print("SUCCESS CRITERIA:")
    print("="*70)
    print(f"[OK] FEM L2 error < 1%:              {metrics['relative_l2_error_percent']:.2f}% "
          f"{'PASS [OK]' if metrics['relative_l2_error_percent'] < 1.0 else 'FAIL [FAIL]'}")
    print(f"[OK] Tip error < 5%:                 {metrics['tip_error_percent']:.2f}% "
          f"{'PASS [OK]' if metrics['tip_error_percent'] < 5.0 else 'FAIL [FAIL]'}")
    print(f"[OK] Final loss < 1e-4:              {history['total'][-1]:.6e} "
          f"{'PASS [OK]' if history['total'][-1] < 1e-4 else 'FAIL [FAIL]'}")

    return metrics, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Corrected Diagnostic Tests for PINN")
    parser.add_argument('--test', type=str, default='all',
                       choices=['all', 'supervised', 'physics', 'bc_sanity'],
                       help='Which test to run')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model for BC sanity check')

    args = parser.parse_args()

    print("\n" + "="*70)
    print("CORRECTED DIAGNOSTIC TEST SUITE")
    print("="*70)
    print("\nUsing fixed implementations:")
    print("  [OK] data/sampling_corrected.py (proper normals)")
    print("  [OK] core/loss_corrected.py (proper BC enforcement)")
    print("  [OK] training/trainer_corrected.py (proper training loop)")
    print()

    if args.test in ['all', 'supervised']:
        test_supervised_learning()

    if args.test in ['all', 'physics']:
        test_physics_only()

    if args.test in ['all', 'bc_sanity']:
        test_bc_sanity(args.model_path)

    print("\n" + "="*70)
    print("DIAGNOSTIC TESTS COMPLETE")
    print("="*70)
    print("\nExpected improvements:")
    print("  Before: Tip = -6.04 (126% error), PDE loss = 0.13, BC loss = 0.98")
    print("  After:  Tip = 14-18 (<20% error), PDE loss < 1e-3, BC loss < 1e-2")
    print("="*70 + "\n")
