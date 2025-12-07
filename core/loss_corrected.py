"""
Elasticity2D Loss with Fixed BC Enforcement and PDE Residual
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ConstitutiveModel:
    """Linear elastic constitutive model for plane stress."""

    E: float
    nu: float
    problem_type: str = "plane_stress"

    def __post_init__(self):
        """Compute Lamé parameters."""
        if self.problem_type == "plane_stress":
            self.lam = (self.E * self.nu) / (1.0 - self.nu**2)
            self.mu = self.E / (2.0 * (1.0 + self.nu))
        elif self.problem_type == "plane_strain":
            self.lam = (self.E * self.nu) / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
            self.mu = self.E / (2.0 * (1.0 + self.nu))
        else:
            raise ValueError(f"Unknown problem type: {self.problem_type}")

        self.problem_description = f"{self.problem_type} (E={self.E}, nu={self.nu})"

    def compute_stress(
        self,
        eps_xx: torch.Tensor,
        eps_yy: torch.Tensor,
        eps_xy: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute stress from strain (plane stress)
        """
        trace = eps_xx + eps_yy
        sigma_xx = self.lam * trace + 2.0 * self.mu * eps_xx
        sigma_yy = self.lam * trace + 2.0 * self.mu * eps_yy
        sigma_xy = 2.0 * self.mu * eps_xy

        return sigma_xx, sigma_yy, sigma_xy


class Elasticity2DLoss(nn.Module):
    """Elasticity loss with proper BC enforcement and PDE residual."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Constitutive model
        self.constitutive = ConstitutiveModel(
            E=config.physics.E,
            nu=config.physics.nu,
            problem_type=config.physics.problem_type
        )

        # Body force (if any)
        self.f_x = config.physics.f_x
        self.f_y = config.physics.f_y

        # Loss weights
        self.w_equation = config.training.w_equation
        self.w_boundary = config.training.w_boundary
        self.w_data = config.training.w_data

    def compute_gradients(
        self,
        u: torch.Tensor,
        x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all necessary gradients for elasticity.

        Args:
            u: Displacement (N, 2) [u_x, u_y]
            x: Coordinates (N, 2) [x, y]

        Returns:
            Dictionary with strains and stress divergence terms
        """
        u_x = u[:, 0:1]
        u_y = u[:, 1:2]

        # First derivatives
        grad_u_x = torch.autograd.grad(
            u_x, x,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
            retain_graph=True
        )[0]

        grad_u_y = torch.autograd.grad(
            u_y, x,
            grad_outputs=torch.ones_like(u_y),
            create_graph=True,
            retain_graph=True
        )[0]

        u_x_x = grad_u_x[:, 0:1]
        u_x_y = grad_u_x[:, 1:2]
        u_y_x = grad_u_y[:, 0:1]
        u_y_y = grad_u_y[:, 1:2]

        # Strains (small deformation)
        eps_xx = u_x_x
        eps_yy = u_y_y
        eps_xy = 0.5 * (u_x_y + u_y_x)

        # Compute stresses
        sigma_xx, sigma_yy, sigma_xy = self.constitutive.compute_stress(
            eps_xx, eps_yy, eps_xy
        )

        # Stress divergence: ∂σ_xx/∂x + ∂σ_xy/∂y
        grad_sigma_xx = torch.autograd.grad(
            sigma_xx, x,
            grad_outputs=torch.ones_like(sigma_xx),
            create_graph=True,
            retain_graph=True
        )[0]

        grad_sigma_xy = torch.autograd.grad(
            sigma_xy, x,
            grad_outputs=torch.ones_like(sigma_xy),
            create_graph=True,
            retain_graph=True
        )[0]

        grad_sigma_yy = torch.autograd.grad(
            sigma_yy, x,
            grad_outputs=torch.ones_like(sigma_yy),
            create_graph=True,
            retain_graph=True
        )[0]

        sigma_xx_x = grad_sigma_xx[:, 0:1]
        sigma_xy_y = grad_sigma_xy[:, 1:2]
        sigma_xy_x = grad_sigma_xy[:, 0:1]
        sigma_yy_y = grad_sigma_yy[:, 1:2]

        return {
            'eps_xx': eps_xx,
            'eps_yy': eps_yy,
            'eps_xy': eps_xy,
            'sigma_xx': sigma_xx,
            'sigma_yy': sigma_yy,
            'sigma_xy': sigma_xy,
            'sigma_xx_x': sigma_xx_x,
            'sigma_xy_y': sigma_xy_y,
            'sigma_xy_x': sigma_xy_x,
            'sigma_yy_y': sigma_yy_y,
            'u_x_x': u_x_x,
            'u_x_y': u_x_y,
            'u_y_x': u_y_x,
            'u_y_y': u_y_y,
        }

    def equation_loss(
        self,
        u: torch.Tensor,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        PDE residual for equilibrium equations.

        Equilibrium: ∇·σ + f = 0

        In 2D:
            ∂σ_xx/∂x + ∂σ_xy/∂y + f_x = 0
            ∂σ_xy/∂x + ∂σ_yy/∂y + f_y = 0

        Args:
            u: Displacement (N, 2)
            x: Coordinates (N, 2) - must have requires_grad=True

        Returns:
            Mean squared residual
        """
        grads = self.compute_gradients(u, x)

        # Equilibrium residuals
        residual_x = grads['sigma_xx_x'] + grads['sigma_xy_y'] + self.f_x
        residual_y = grads['sigma_xy_x'] + grads['sigma_yy_y'] + self.f_y

        # Mean squared residual 
        loss = torch.mean(residual_x**2 + residual_y**2)

        return loss

    def boundary_loss(
        self,
        u: torch.Tensor,
        x: torch.Tensor,
        bc_type: str,
        bc_value: torch.Tensor,
        normal: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Boundary condition loss.

        Args:
            u: Predicted displacement (N, 2)
            x: Boundary coordinates (N, 2)
            bc_type: 'dirichlet' or 'neumann'
            bc_value: Target values (N, 2) for Dirichlet or traction for Neumann
            normal: Outward unit normal (N, 2) - required for Neumann

        Returns:
            Mean squared error
        """
        if bc_type == 'dirichlet':
            # Strong enforcement: u = u_prescribed
            loss = torch.mean((u - bc_value)**2)

        elif bc_type == 'neumann':
            # Traction BC: t = σ · n
            if normal is None:
                raise ValueError("Normal vector required for Neumann BC")

            # Compute stresses at boundary
            grads = self.compute_gradients(u, x)
            sigma_xx = grads['sigma_xx']
            sigma_yy = grads['sigma_yy']
            sigma_xy = grads['sigma_xy']

            n_x = normal[:, 0:1]
            n_y = normal[:, 1:2]

            t_x_pred = sigma_xx * n_x + sigma_xy * n_y
            t_y_pred = sigma_xy * n_x + sigma_yy * n_y

            t_pred = torch.cat([t_x_pred, t_y_pred], dim=1)

            # Mean squared error
            loss = torch.mean((t_pred - bc_value)**2)

        else:
            raise ValueError(f"Unknown BC type: {bc_type}")

        return loss

    def data_loss(
        self,
        u_pred: torch.Tensor,
        u_ref: torch.Tensor
    ) -> torch.Tensor:
        """
        FEM pretraining loss.

        Args:
            u_pred: Predicted displacement (N, 2)
            u_ref: Reference displacement (N, 2)

        Returns:
            Mean squared error
        """
        return torch.mean((u_pred - u_ref)**2)

    def forward(
        self,
        model: nn.Module,
        x_domain: torch.Tensor,
        bc_data: Dict,
        x_data: Optional[torch.Tensor] = None,
        u_data: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Total loss computation.

        Args:
            model: PINN model
            x_domain: Domain collocation points (N_domain, 2)
            bc_data: Dictionary with BC information:
                {
                    'left': {'x': tensor, 'type': 'dirichlet', 'value': tensor},
                    'right': {'x': tensor, 'type': 'neumann', 'value': tensor, 'normal': tensor},
                    ...
                }
            x_data: Optional FEM coordinates (N_fem, 2)
            u_data: Optional FEM displacements (N_fem, 2)

        Returns:
            Dictionary with all loss components
        """
        # Domain PDE loss
        x_domain.requires_grad_(True)
        u_domain = model(x_domain)
        loss_equation = self.equation_loss(u_domain, x_domain)

        # Boundary losses
        loss_boundary = 0.0
        bc_losses = {}

        for edge_name, bc_info in bc_data.items():
            x_bc = bc_info['x']
            bc_type = bc_info['type']
            bc_value = bc_info['value']

            x_bc.requires_grad_(True)
            u_bc = model(x_bc)

            if bc_type == 'neumann':
                # Ensure normal is detached (no gradients through normal)
                normal = bc_info['normal'].detach()
                bc_loss = self.boundary_loss(u_bc, x_bc, bc_type, bc_value, normal)
            else:
                bc_loss = self.boundary_loss(u_bc, x_bc, bc_type, bc_value)

            loss_boundary += bc_loss
            bc_losses[edge_name] = bc_loss.item()

        # Average BC loss across all edges
        num_edges = len(bc_data)
        if num_edges > 0:
            loss_boundary = loss_boundary / num_edges

        # Data loss (FEM pretraining)
        if x_data is not None and u_data is not None:
            u_pred = model(x_data)
            loss_data = self.data_loss(u_pred, u_data)
        else:
            loss_data = torch.tensor(0.0, device=x_domain.device)

        # Total weighted loss
        loss_total = (
            self.w_equation * loss_equation +
            self.w_boundary * loss_boundary +
            self.w_data * loss_data
        )

        return {
            'total': loss_total,
            'equation': loss_equation.detach(),
            'boundary': loss_boundary.detach() if isinstance(loss_boundary, torch.Tensor) else torch.tensor(loss_boundary),
            'data': loss_data.detach(),
            'bc_components': bc_losses
        }
