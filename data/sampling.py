import numpy as np
import torch
from config.config import Config
from data import geometry
#from .geometry import QuadrilateralDomain

class DomainSampler:
    """Generate collocation points in the domain"""
    
    def __init__(self, geometry, device='cpu', N=4096, N_bc=64):
        self.geometry = geometry
        self.device = device
        self.N = N
        self.N_bc = N_bc
    
    # def new_training_set(self):
    #     self.sample_points()
    #     self.dbc_labels = self.make_dibc_labels(lambda x: torch.zeros(x.shape).to(device))
    #     self.nbc_labels = self.make_nebc_labels(neumann_shear)
    #     self.n_nbc = self.compute_surface_normal()
    
    def x_transform(self, x_phys: torch.Tensor) -> torch.Tensor:
        """
        Map physical coordinates (x, y) in the quadrilateral domain
        to normalized coordinates (x', y') in [-1, 1] x [-1, 1].

        x_phys: tensor of shape (N, 2) with [x, y] in physical space.
        """
        # Split coordinates
        x = x_phys[:, 0]  # shape (N,)
        y = x_phys[:, 1]  # shape (N,)

        # Domain bounds for x
        x_min = self.geometry.x_min
        x_max = self.geometry.x_max

        # Normalize x to [-1, 1]
        x_norm = 2.0 * (x - x_min) / (x_max - x_min) - 1.0

        # Normalize y to [-1, 1] within its local vertical band
        y_norm = 2.0 * (y - self.geometry.y_lower(x)) / (self.geometry.y_upper(x) - self.geometry.y_lower(x)) - 1.0

        # Stack back to (N, 2)
        x_transformed = torch.stack((x_norm, y_norm), dim=1)

        return x_transformed
    
    def sample_collocation_points(self, n_points: int | None = None):
        """Sample collocation points in the domain interior for physics loss."""

        if n_points is None:
            n_points = self.N

        # 1) Sample x uniformly in [x_min, x_max]
        x_min = self.geometry.x_min
        x_max = self.geometry.x_max
        col_x = np.random.uniform(x_min, x_max, n_points)

        # 2) For each x, compute lower and upper y on the sloped boundaries
        y_lower = self.geometry.y_lower(col_x)  # bottom curve
        y_upper = self.geometry.y_upper(col_x)  # top curve

        # 3) Sample a y between y_lower and y_upper
        y_ratio = np.random.uniform(0.0, 1.0, n_points)
        col_y = y_lower + (y_upper - y_lower) * y_ratio

        # 4) Stack into (x, y) pairs
        x_col = np.stack((col_x, col_y), axis=1)

        # 5) Convert to torch tensor
        x_col_original = torch.tensor(
            x_col,
            dtype=torch.float32,
            requires_grad=True,
            device=self.device,
        )
    
        x_col_transformed = self.x_transform(x_col_original)

        return x_col_original, x_col_transformed



    def sample_boundary(self, n_points_per_edge: int, device='cpu'):
        """
        Sample points on domain boundaries.
        
        Returns:
            Dictionary with boundary points for each edge
        """
        boundaries = {}

        left_edge = np.array([geometry.lower_left[1], geometry.upper_left[1]])
        right_edge = np.array([geometry.lower_right[1], geometry.upper_right[1]])
        
        # Left edge (x=0)
        y_left = np.linspace(self.config.left_edge[0], self.config.left_edge[1], n_points_per_edge)
        x_left = np.full_like(y_left, self.config.lower_left[0])
        boundaries['left'] = torch.tensor(
            np.stack([x_left, y_left], axis=1),
            dtype=torch.float32, device=device, requires_grad=True
        )
        
        # Right edge (x=Lx)
        y_right = np.linspace(self.config.right_edge[0], self.config.right_edge[1], n_points_per_edge)
        x_right = np.full_like(y_right, self.config.lower_right[0])
        boundaries['right'] = torch.tensor(
            np.stack([x_right, y_right], axis=1),
            dtype=torch.float32, device=device, requires_grad=True
        )
        
        # Bottom edge (y=0)
        x_bottom = np.linspace(self.config.lower_left[0], self.config.lower_right[0], n_points_per_edge)
        y_bottom = self.config.lower_bc(x_bottom) 
        boundaries['bottom'] = torch.tensor(
            np.stack([x_bottom, y_bottom], axis=1),
            dtype=torch.float32, device=device, requires_grad=True
        )
        
        # Top edge (y=Ly)
        x_top = np.linspace(self.config.upper_left[0], self.config.upper_right[0], n_points_per_edge)
        y_top = self.config.upper_bc(x_top)
        boundaries['top'] = torch.tensor(
            np.stack([x_top, y_top], axis=1),
            dtype=torch.float32, device=device, requires_grad=True
        )
        
        return boundaries
