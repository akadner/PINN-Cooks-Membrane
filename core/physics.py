from config.config import PhysicsConfig

class ConstitutiveLaw:
    """Base class for constitutive laws"""
    
    def __init__(self, config: PhysicsConfig):
        self.config = config
    
    def compute_strain(self, u_x, u_y):
        raise NotImplementedError

    def compute_stress(self, strain, **kwargs):
        """Compute stress from strain assuming plane strain"""
        raise NotImplementedError


class LinearElastic(ConstitutiveLaw):
    """Linear elastic constitutive law"""
    
    def __init__(self, config: PhysicsConfig):
        super().__init__(config)
        
        # Compute Lamé parameters
        E = config.E
        nu = config.nu
        
        if config.problem_type == "plane_strain":
            self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        elif config.problem_type == "plane_stress":
            self.lam = E * nu / (1 - nu**2)
            self.mu = E / (2 * (1 + nu))
            self.mu = E / (2 * (1 + nu))
        else:
            raise ValueError(f"Unknown problem type: {config.problem_type}")
    
    def compute_stress(self, eps_xx, eps_yy, eps_xy):
        """
        Compute stress from strain (2D).
        
        Args:
            eps_xx, eps_yy: Normal strains
            eps_xy: Shear strain
        
        Returns:
            sigma_xx, sigma_yy, sigma_xy: Stress components
        """
        trace_eps = eps_xx + eps_yy
        
        sigma_xx = self.lam * trace_eps + 2 * self.mu * eps_xx
        sigma_yy = self.lam * trace_eps + 2 * self.mu * eps_yy
        sigma_xy = 2 * self.mu * eps_xy
        
        return sigma_xx, sigma_yy, sigma_xy


class NeoHookean(ConstitutiveLaw):
    """Neo-Hookean hyperelastic model (example for nonlinear elasticity)"""
    
    def __init__(self, config: PhysicsConfig):
        super().__init__(config)
        self.mu = config.E / (2 * (1 + config.nu))
        self.lam = config.E * config.nu / ((1 + config.nu) * (1 - 2 * config.nu))
    
    def compute_stress(self, F):
        """
        Compute Cauchy stress from deformation gradient.
        
        Args:
            F: Deformation gradient tensor
        
        Returns:
            sigma: Cauchy stress tensor
        """
        # Placeholder - implement actual Neo-Hookean model
        raise NotImplementedError("Neo-Hookean model implementation needed")