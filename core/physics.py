"""
Physics definitions for solid mechanics problems.

This module contains constitutive laws that define material behavior,
relating strains to stresses according to material properties.
"""

from __future__ import annotations
from typing import Tuple
import torch
from config.config import PhysicsConfig


class ConstitutiveLaw:
    """
    Base class for constitutive laws in solid mechanics.

    Constitutive laws define the material-specific relationship between
    stress and strain (and potentially other state variables).
    """

    def __init__(self, config: PhysicsConfig):
        """
        Initialize constitutive law with material properties.

        Args:
            config: Physics configuration containing material parameters
        """
        self.config = config
        self.E = config.E  # Young's modulus
        self.nu = config.nu  # Poisson's ratio
        self.problem_type = config.problem_type  # plane_stress or plane_strain

    def compute_stress(
        self,
        eps_xx: torch.Tensor,
        eps_yy: torch.Tensor,
        eps_xy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute stress components from strain components.

        Args:
            eps_xx: Normal strain in x-direction, shape (N, 1)
            eps_yy: Normal strain in y-direction, shape (N, 1)
            eps_xy: Shear strain, shape (N, 1)

        Returns:
            Tuple of (sigma_xx, sigma_yy, sigma_xy), each with shape (N, 1)
        """
        raise NotImplementedError("Subclass must implement compute_stress()")

    def compute_elastic_energy(
        self,
        eps_xx: torch.Tensor,
        eps_yy: torch.Tensor,
        eps_xy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute elastic strain energy density.

        Args:
            eps_xx, eps_yy, eps_xy: Strain components

        Returns:
            Strain energy density W(ε), shape (N, 1)
        """
        raise NotImplementedError("Subclass must implement compute_elastic_energy()")


class LinearElastic(ConstitutiveLaw):
    """
    Linear elastic constitutive law for 2D problems.

    Supports both plane stress and plane strain formulations.
    """

    def __init__(self, config: PhysicsConfig):
        """
        Initialize linear elastic material.

        Args:
            config: Physics configuration with E, nu, problem_type
        """
        super().__init__(config)

        E = config.E
        nu = config.nu

        # Compute Lamé parameters based on problem type
        if config.problem_type == "plane_strain":
            # Plane strain: ε_zz = 0
            self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
            self.mu = E / (2 * (1 + nu))
            self.problem_description = "Plane Strain (ε_zz = 0)"

        elif config.problem_type == "plane_stress":
            # Plane stress: σ_zz = 0
            # Modified Lamé parameter for 2D stress-strain relation
            self.lam = E * nu / (1 - nu**2)
            self.mu = E / (2 * (1 + nu))
            self.problem_description = "Plane Stress (σ_zz = 0)"

        else:
            raise ValueError(
                f"Unknown problem type: {config.problem_type}. "
                f"Use 'plane_strain' or 'plane_stress'."
            )

        # Store material properties for reference
        self.bulk_modulus = self._compute_bulk_modulus()

    def _compute_bulk_modulus(self) -> float:
        """
        Compute bulk modulus K = E / [3(1 - 2nu)].

        For nearly incompressible materials (nu → 0.5), K → ∞.
        """
        if self.problem_type == "plane_strain":
            # 3D bulk modulus
            K = self.E / (3 * (1 - 2 * self.nu))
        else:
            # Plane stress has different effective bulk modulus
            K = self.E / (2 * (1 - self.nu))
        return K

    def compute_stress(
        self,
        eps_xx: torch.Tensor,
        eps_yy: torch.Tensor,
        eps_xy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute 2D stress components from strain using linear elasticity.

        Implements the Navier elasticityconstitutive relation

        Args:
            eps_xx: Normal strain in x-direction, shape (N, 1)
            eps_yy: Normal strain in y-direction, shape (N, 1)
            eps_xy: Shear strain (engineering), shape (N, 1)

        Returns:
            Tuple of (sigma_xx, sigma_yy, sigma_xy), each with shape (N, 1)
        """
        # Trace of strain tensor (volumetric strain)
        trace_eps = eps_xx + eps_yy

        # Compute stress components
        sigma_xx = self.lam * trace_eps + 2 * self.mu * eps_xx
        sigma_yy = self.lam * trace_eps + 2 * self.mu * eps_yy
        sigma_xy = 2 * self.mu * eps_xy

        return sigma_xx, sigma_yy, sigma_xy

    def compute_elastic_energy(
        self,
        eps_xx: torch.Tensor,
        eps_yy: torch.Tensor,
        eps_xy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute elastic strain energy density.

        Args:
            eps_xx, eps_yy, eps_xy: Strain components

        Returns:
            Strain energy density W(ε), shape (N, 1)
        """
        trace_eps = eps_xx + eps_yy

        # Volumetric energy
        W_vol = 0.5 * self.lam * trace_eps**2

        # Deviatoric energy
        W_dev = self.mu * (eps_xx**2 + eps_yy**2 + 2 * eps_xy**2)

        # Total strain energy density
        W = W_vol + W_dev

        return W

    def compute_out_of_plane_stress(
        self,
        eps_xx: torch.Tensor,
        eps_yy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute out-of-plane stress component sigma_zz

        Args:
            eps_xx, eps_yy: In-plane strain components

        Returns:
            Out-of-plane stress sigma_zz, shape (N, 1)
        """
        if self.problem_type == "plane_stress":
            # Plane stress
            return torch.zeros_like(eps_xx)
        else:
            # Plane strain
            trace_eps = eps_xx + eps_yy
            sigma_zz = self.lam * trace_eps
            return sigma_zz

    def compute_out_of_plane_strain(
        self,
        eps_xx: torch.Tensor,
        eps_yy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute out-of-plane strain component

        Args:
            eps_xx, eps_yy: In-plane strain components

        Returns:
            Out-of-plane strain ε_zz, shape (N, 1)
        """
        if self.problem_type == "plane_strain":
            # Plane strain
            return torch.zeros_like(eps_xx)
        else:
            # Plane stress
            trace_eps = eps_xx + eps_yy
            eps_zz = -self.nu * trace_eps / (1 - self.nu)
            return eps_zz

    def compute_von_mises_stress(
        self,
        sigma_xx: torch.Tensor,
        sigma_yy: torch.Tensor,
        sigma_xy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute von Mises stress for yield criterion.

        Args:
            sigma_xx, sigma_yy, sigma_xy: Stress components

        Returns:
            von Mises stress sigma_vm, shape (N, 1)
        """
        if self.problem_type == "plane_stress":
            # Plane stress
            sigma_vm = torch.sqrt(
                sigma_xx**2 - sigma_xx * sigma_yy + sigma_yy**2 + 3 * sigma_xy**2
            )
        else:
            # Plane strain
            sigma_zz = self.nu * (sigma_xx + sigma_yy)

            # General 3D formula
            sigma_vm = torch.sqrt(
                0.5 * (
                    (sigma_xx - sigma_yy)**2 +
                    (sigma_yy - sigma_zz)**2 +
                    (sigma_zz - sigma_xx)**2
                ) + 3 * sigma_xy**2
            )

        return sigma_vm

    def get_elasticity_matrix(self) -> torch.Tensor:
        """
        Get the 3x3 elasticity matrix C for 2D problems.

        Returns:
            Elasticity matrix C, shape (3, 3)
        """
        C = torch.zeros(3, 3)
        C[0, 0] = self.lam + 2 * self.mu  # C_11
        C[1, 1] = self.lam + 2 * self.mu  # C_22
        C[0, 1] = self.lam                # C_12
        C[1, 0] = self.lam                # C_21
        C[2, 2] = 2 * self.mu             # C_33 (shear)

        return C

    def __repr__(self) -> str:
        """String representation of the constitutive law."""
        return (
            f"LinearElastic(\n"
            f"  Problem: {self.problem_description}\n"
            f"  E = {self.E:.3e},\n"
            f"  ν = {self.nu:.6f},\n"
            f"  λ = {self.lam:.3e},\n"
            f"  μ = {self.mu:.3e},\n"
            f"  K = {self.bulk_modulus:.3e}\n"
            f")"
        )


# class NeoHookean(ConstitutiveLaw):
#     """
#     Neo-Hookean hyperelastic model for finite strain elasticity.

#     This is a placeholder for future nonlinear elasticity implementation.
#     """

#     def __init__(self, config: PhysicsConfig):
#         """Initialize Neo-Hookean material."""
#         super().__init__(config)

#         # Compute material parameters
#         self.mu = config.E / (2 * (1 + config.nu))
#         self.lam = config.E * config.nu / ((1 + config.nu) * (1 - 2 * config.nu))

#     def compute_stress(
#         self,
#         eps_xx: torch.Tensor,
#         eps_yy: torch.Tensor,
#         eps_xy: torch.Tensor,
#     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#         """
#         Placeholder for Neo-Hookean stress computation.

#         Note: Neo-Hookean requires deformation gradient F, not small strains.
#         This interface is for compatibility with the base class.
#         """
#         raise NotImplementedError(
#             "Neo-Hookean model requires finite strain formulation. "
#             "Use LinearElastic for small strain problems."
#         )

#     def compute_elastic_energy(
#         self,
#         eps_xx: torch.Tensor,
#         eps_yy: torch.Tensor,
#         eps_xy: torch.Tensor,
#     ) -> torch.Tensor:
#         """Placeholder for Neo-Hookean energy."""
#         raise NotImplementedError("Neo-Hookean energy computation not implemented.")