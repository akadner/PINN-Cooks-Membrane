import torch
import torch.nn as nn
from config.config import Config
from .physics import ConstitutiveLaw

class PhysicsLoss:
    """
    Base class for computing physics-based loss functions.
    
    Enforces:
    1. Governing equations (PDE residuals)
    2. Boundary conditions
    3. Constitutive laws
    """
    
    def __init__(self, config: Config, constitutive_law: ConstitutiveLaw):
        self.config = config
        self.constitutive = constitutive_law
    
    def compute_gradients(self, u, x):
        """
        Compute gradients of network output w.r.t. input.
        
        Args:
            u: Network output (e.g., displacement)
            x: Input coordinates
        
        Returns:
            Dictionary of gradients
        """

        
        raise NotImplementedError
    
    def equation_loss(self, model, x):
        """
        Compute PDE residual loss (equilibrium equations).
        
        Args:
            model: PINN model
            x: Collocation points
        
        Returns:
            Loss value
        """
        raise NotImplementedError
    
    def boundary_loss(self, model, x_bc, bc_type, bc_value):
        """
        Compute boundary condition loss.
        
        Args:
            model: PINN model
            x_bc: Boundary points
            bc_type: 'dirichlet' or 'neumann'
            bc_value: Prescribed boundary value
        
        Returns:
            Loss value
        """
        raise NotImplementedError
    
    def total_loss(self, model, x_domain, x_boundary, bc_data):
        """
        Compute total loss (weighted sum of all terms).
        
        Args:
            model: PINN model
            x_domain: Domain collocation points
            x_boundary: Boundary collocation points
            bc_data: Dictionary of boundary conditions
        
        Returns:
            total_loss, loss_dict (breakdown of loss components)
        """
        w_eq = self.config.training.w_equation
        w_bc = self.config.training.w_boundary
        
        # Equation loss
        loss_eq = self.equation_loss(model, x_domain)
        
        # Boundary loss
        loss_bc = 0.0
        for bc_name, bc_info in bc_data.items():
            loss_bc += self.boundary_loss(
                model, 
                bc_info['points'], 
                bc_info['type'], 
                bc_info['value']
            )
        
        # Total loss
        total = w_eq * loss_eq + w_bc * loss_bc
        
        loss_dict = {
            'total': total.item(),
            'equation': loss_eq.item(),
            'boundary': loss_bc.item() if isinstance(loss_bc, torch.Tensor) else loss_bc
        }
        
        return total, loss_dict


class Elasticity2DLoss(PhysicsLoss):
    """Loss computation for 2D elasticity problems"""
    
    def compute_gradients(self, u, x):
        """
        Compute strain components from displacement field.
        
        Args:
            u: Displacement [u_x, u_y]
            x: Coordinates [x, y]
        
        Returns:
            Dictionary with strain components
        """
        u_x = u[:, 0:1]
        u_y = u[:, 1:2]
        x_coord = x[:, 0:1]
        y_coord = x[:, 1:2]
        
        # First derivatives
        du_x_dx = torch.autograd.grad(u_x, x_coord, torch.ones_like(u_x),
                                      create_graph=True, retain_graph=True)[0]
        du_x_dy = torch.autograd.grad(u_x, y_coord, torch.ones_like(u_x),
                                      create_graph=True, retain_graph=True)[0]
        du_y_dx = torch.autograd.grad(u_y, x_coord, torch.ones_like(u_y),
                                      create_graph=True, retain_graph=True)[0]
        du_y_dy = torch.autograd.grad(u_y, y_coord, torch.ones_like(u_y),
                                      create_graph=True, retain_graph=True)[0]
        
        # Strain components
        eps_xx = du_x_dx
        eps_yy = du_y_dy
        eps_xy = 0.5 * (du_x_dy + du_y_dx)
        
        return {
            'eps_xx': eps_xx,
            'eps_yy': eps_yy,
            'eps_xy': eps_xy,
            'du_x_dx': du_x_dx,
            'du_x_dy': du_x_dy,
            'du_y_dx': du_y_dx,
            'du_y_dy': du_y_dy
        }
    
    def equation_loss(self, model, x):
        """
        Equilibrium equations: div(sigma) = 0
        
        Returns:
            MSE of equilibrium residuals
        """
        x.requires_grad_(True)
        u = model(x)
        
        # Compute strains
        grads = self.compute_gradients(u, x)
        
        # Compute stresses
        sigma_xx, sigma_yy, sigma_xy = self.constitutive.compute_stress(
            grads['eps_xx'], grads['eps_yy'], grads['eps_xy']
        )
        
        # Stress divergence
        x_coord = x[:, 0:1]
        y_coord = x[:, 1:2]
        
        dsigma_xx_dx = torch.autograd.grad(sigma_xx, x_coord, torch.ones_like(sigma_xx),
                                          create_graph=True, retain_graph=True)[0]
        dsigma_xy_dy = torch.autograd.grad(sigma_xy, y_coord, torch.ones_like(sigma_xy),
                                          create_graph=True, retain_graph=True)[0]
        dsigma_xy_dx = torch.autograd.grad(sigma_xy, x_coord, torch.ones_like(sigma_xy),
                                          create_graph=True, retain_graph=True)[0]
        dsigma_yy_dy = torch.autograd.grad(sigma_yy, y_coord, torch.ones_like(sigma_yy),
                                          create_graph=True, retain_graph=True)[0]
        
        # Equilibrium residuals
        eq_x = dsigma_xx_dx + dsigma_xy_dy
        eq_y = dsigma_xy_dx + dsigma_yy_dy
        
        return torch.mean(eq_x**2 + eq_y**2)
    
    def boundary_loss(self, model, x_bc, bc_type, bc_value):
        """Boundary condition loss"""
        if bc_type == 'dirichlet':
            # Prescribed displacement
            u_pred = model(x_bc)
            return torch.mean((u_pred - bc_value)**2)
        
        elif bc_type == 'neumann':
            # Prescribed traction
            x_bc.requires_grad_(True)
            u = model(x_bc)
            
            grads = self.compute_gradients(u, x_bc)
            sigma_xx, sigma_yy, sigma_xy = self.constitutive.compute_stress(
                grads['eps_xx'], grads['eps_yy'], grads['eps_xy']
            )
            
            # Compute traction (requires normal vector)
            # Placeholder - implement based on boundary geometry
            t_pred = sigma_xx  # Simplified
            return torch.mean((t_pred - bc_value)**2)
        
        else:
            return torch.tensor(0.0)