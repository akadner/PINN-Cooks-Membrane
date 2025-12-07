"""
Training loop with proper BC enforcement and loss handling
"""

import torch
import torch.nn as nn
from torch.optim import Adam, LBFGS
from typing import List, Dict, Optional, Callable
from pathlib import Path
import numpy as np


class Trainer:
    """PINN trainer with proper BC handling."""

    def __init__(
        self,
        model: nn.Module,
        loss_computer,
        sampler,
        config,
        callbacks: Optional[List] = None,
        device: str = 'cpu'
    ):
        self.model = model
        self.loss_computer = loss_computer
        self.sampler = sampler
        self.config = config
        self.callbacks = callbacks or []
        self.device = device

        # Training state
        self.current_epoch = 0
        self.history = {
            'total': [],
            'equation': [],
            'boundary': [],
            'data': []
        }

        # Load FEM data if pretraining enabled
        self.fem_coords = None
        self.fem_disp = None
        if config.training.use_fem_pretraining:
            self._load_fem_data()

    def _load_fem_data(self):
        """Load FEM reference data for pretraining."""
        from evaluation import load_fem_data

        coords_file = Path(self.config.reference.fem_dir) / self.config.reference.coords_file
        disp_file = Path(self.config.reference.fem_dir) / self.config.reference.disp_file

        if coords_file.exists() and disp_file.exists():
            coords_fem, disp_fem = load_fem_data(str(coords_file), str(disp_file))

            # Convert to tensors (physical coordinates)
            coords_fem_phys = torch.tensor(coords_fem, dtype=torch.float32)
            disp_fem_phys = torch.tensor(disp_fem, dtype=torch.float32)

            # Transform to normalized coordinates
            self.fem_coords = self.sampler.x_transform(coords_fem_phys.to(self.device))
            self.fem_disp = disp_fem_phys.to(self.device)

            print(f"[OK] Loaded FEM data: {self.fem_coords.shape[0]} points")
        else:
            print(f"[WARN] FEM files not found, pretraining disabled")
            self.config.training.use_fem_pretraining = False

    def _create_bc_data(self) -> Dict:
        """
        Create boundary condition data with proper normals.

        Returns:
            Dictionary with BC information for each edge
        """
        n_bc = self.config.training.n_boundary

        # Sample boundary points (returns normalized coordinates)
        boundary_points = self.sampler.sample_boundary(n_bc)

        bc_data = {}

        # Left edge: DIRICHLET (clamped, u = 0)
        bc_data['left'] = {
            'x': boundary_points['left'],
            'type': 'dirichlet',
            'value': torch.zeros(n_bc, 2, device=self.device)
        }

        # Right edge: NEUMANN (applied traction t = [0, 6.25])
        normal_right = self.sampler.get_boundary_normals('right', n_bc)
        bc_data['right'] = {
            'x': boundary_points['right'],
            'type': 'neumann',
            'value': torch.tensor([[0.0, 6.25]], device=self.device).repeat(n_bc, 1),
            'normal': normal_right.detach()  
        }

        # Bottom edge: NEUMANN (free, t = 0)
        normal_bottom = self.sampler.get_boundary_normals('bottom', n_bc)
        bc_data['bottom'] = {
            'x': boundary_points['bottom'],
            'type': 'neumann',
            'value': torch.zeros(n_bc, 2, device=self.device),
            'normal': normal_bottom.detach()
        }

        # Top edge: NEUMANN (free, t = 0)
        normal_top = self.sampler.get_boundary_normals('top', n_bc)
        bc_data['top'] = {
            'x': boundary_points['top'],
            'type': 'neumann',
            'value': torch.zeros(n_bc, 2, device=self.device),
            'normal': normal_top.detach()
        }

        return bc_data

    def _training_step(
        self,
        optimizer: torch.optim.Optimizer,
        x_domain: torch.Tensor,
        bc_data: Dict,
        x_data: Optional[torch.Tensor] = None,
        u_data: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Single training step.

        Returns:
            Dictionary with loss values
        """
        optimizer.zero_grad()

        # Forward pass
        losses = self.loss_computer(
            self.model,
            x_domain,
            bc_data,
            x_data=x_data,
            u_data=u_data
        )

        # Backward pass
        losses['total'].backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        # Check for NaN
        if torch.isnan(losses['total']):
            print(f"⚠ NaN detected at epoch {self.current_epoch}, skipping update")
            return {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}

        # Optimizer step
        optimizer.step()

        # Convert to float for logging
        return {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}

    def _pretrain_fem(self):
        """FEM pretraining phase."""
        if not self.config.training.use_fem_pretraining:
            return

        if self.fem_coords is None or self.fem_disp is None:
            print("FEM data not loaded, skipping pretraining")
            return

        print("\n" + "="*70)
        print("FEM PRETRAINING")
        print("="*70)
        print(f"Epochs: {self.config.training.fem_pretrain_epochs}")
        print(f"Learning rate: {self.config.training.fem_pretrain_lr}")

        optimizer = Adam(self.model.parameters(), lr=self.config.training.fem_pretrain_lr)

        # Temporarily disable physics losses
        original_w_eq = self.loss_computer.w_equation
        original_w_bc = self.loss_computer.w_boundary
        self.loss_computer.w_equation = 0.0
        self.loss_computer.w_boundary = 0.0

        for epoch in range(self.config.training.fem_pretrain_epochs):
            optimizer.zero_grad()

            # Predict on FEM points
            u_pred = self.model(self.fem_coords)

            # MSE loss
            loss = torch.mean((u_pred - self.fem_disp)**2)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            if (epoch + 1) % 100 == 0:
                print(f"  Pretrain Epoch {epoch+1:4d}/{self.config.training.fem_pretrain_epochs}: Loss = {loss.item():.6e}")

        # Restore physics loss weights
        self.loss_computer.w_equation = original_w_eq
        self.loss_computer.w_boundary = original_w_bc

        print(f"[OK] FEM pretraining completed\n")

    def train(self) -> Dict[str, List[float]]:
        """
        Main training loop.

        Returns:
            Training history
        """
        # FEM pretraining
        self._pretrain_fem()

        # Main training
        print("="*70)
        print("PHYSICS-INFORMED TRAINING")
        print("="*70)

        optimizer = Adam(
            self.model.parameters(),
            lr=self.config.training.learning_rate
        )

        # Initial sampling
        x_domain, _ = self.sampler.sample_collocation_points(
            self.config.training.n_domain,
            adaptive=False
        )
        bc_data = self._create_bc_data()

        # Training loop
        for epoch in range(self.config.training.epochs):
            self.current_epoch = epoch

            # Resample periodically
            if epoch % self.config.training.resample_every == 0 and epoch > 0:
                x_domain, _ = self.sampler.sample_collocation_points(
                    self.config.training.n_domain,
                    adaptive=False
                )
                bc_data = self._create_bc_data()

            # Training step
            self.model.train()

            # Use FEM data if available and w_data > 0
            x_fem = self.fem_coords if (self.fem_coords is not None and self.config.training.w_data > 0) else None
            u_fem = self.fem_disp if (self.fem_disp is not None and self.config.training.w_data > 0) else None

            losses = self._training_step(
                optimizer,
                x_domain,
                bc_data,
                x_data=x_fem,
                u_data=u_fem
            )

            # Record history
            self.history['total'].append(losses['total'])
            self.history['equation'].append(losses['equation'])
            self.history['boundary'].append(losses['boundary'])
            self.history['data'].append(losses['data'])

            # Callbacks
            for callback in self.callbacks:
                callback(epoch, losses, self.model)

        print("\n[OK] Training completed")
        return self.history

    def train_lbfgs(
        self,
        max_iter: int = 1000,
        max_eval: Optional[int] = None,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 1e-9,
        history_size: int = 100
    ) -> Dict[str, List[float]]:
        """
        L-BFGS training with proper closure.

        Args:
            max_iter: Maximum iterations
            max_eval: Maximum evaluations (default: max_iter * 1.25)
            tolerance_grad: Termination tolerance on first order optimality
            tolerance_change: Termination tolerance on function value/parameter changes
            history_size: History size for L-BFGS

        Returns:
            Training history
        """
        print("\n" + "="*70)
        print("L-BFGS REFINEMENT")
        print("="*70)
        print(f"Max iterations: {max_iter}")

        if max_eval is None:
            max_eval = int(max_iter * 1.25)

        optimizer = LBFGS(
            self.model.parameters(),
            max_iter=max_iter,
            max_eval=max_eval,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            history_size=history_size,
            line_search_fn="strong_wolfe"
        )

        # Sample once for L-BFGS
        x_domain, _ = self.sampler.sample_collocation_points(
            self.config.training.n_domain,
            adaptive=False
        )
        bc_data = self._create_bc_data()

        # Iteration counter (for logging outside closure)
        iteration = [0]
        last_loss = [None]

        def closure():
            """Closure without logging."""
            optimizer.zero_grad()

            # Forward pass
            losses = self.loss_computer(
                self.model,
                x_domain,
                bc_data,
                x_data=None,
                u_data=None
            )

            # Backward pass
            losses['total'].backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Store for logging (outside closure)
            last_loss[0] = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}

            return losses['total']

        # Single optimizer step with all iterations inside
        self.model.train()
        optimizer.step(closure)

        # Log final result
        if last_loss[0] is not None:
            print(f"\nL-BFGS Final Loss:")
            print(f"  Total:    {last_loss[0]['total']:.6e}")
            print(f"  Equation: {last_loss[0]['equation']:.6e}")
            print(f"  Boundary: {last_loss[0]['boundary']:.6e}")

            # Add to history
            self.history['total'].append(last_loss[0]['total'])
            self.history['equation'].append(last_loss[0]['equation'])
            self.history['boundary'].append(last_loss[0]['boundary'])
            self.history['data'].append(last_loss[0]['data'])

        print("[OK] L-BFGS refinement completed")
        return self.history


class LoggingCallback:
    """Callback for logging during training."""

    def __init__(self, log_every: int = 50):
        self.log_every = log_every

    def __call__(self, epoch: int, losses: Dict[str, float], model: nn.Module):
        if (epoch + 1) % self.log_every == 0:
            print(f"Epoch {epoch+1:5d}: "
                  f"Total={losses['total']:.6e}, "
                  f"PDE={losses['equation']:.6e}, "
                  f"BC={losses['boundary']:.6e}")


class CheckpointCallback:
    """Callback for saving checkpoints."""

    def __init__(self, save_dir: str, save_every: int = 500):
        self.save_dir = Path(save_dir)
        self.save_every = save_every
        self.save_dir.mkdir(exist_ok=True, parents=True)

    def __call__(self, epoch: int, losses: Dict[str, float], model: nn.Module):
        if (epoch + 1) % self.save_every == 0:
            checkpoint_path = self.save_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), checkpoint_path)
