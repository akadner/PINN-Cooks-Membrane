import numpy as np
import torch
from torch.nn import Sequential, Linear
from config.config import Config

class QuadrilateralDomain:
    def __init__(self, geometry, device, N_bc=64):
        self.geometry = geometry
        self.device = device
        self.N_bc = N_bc
        
        # Bounds in x direction
        self.x_min = 0.0
        self.x_max = 48.0
        
        # Lower and upper boundary curves
        self.y_lower = lambda x: 11.0 * x / 12.0
        self.y_upper = lambda x: x / 3.0 + 44.0

    def is_inside(self, x, y):
        inside_x = (x >= self.x_min) & (x <= self.x_max)
        inside_y = (y >= self.y_lower(x)) & (y <= self.y_upper(x))
        return inside_x & inside_y
    

    def get_boundary_points(self, n_points):
        """Sample boundary points for Dirichlet and Neumann boundary conditions."""
        n = n_points // 4  # Divide points among 4 edges


        # dirichlet points:
        di_y = np.random.uniform(self.geometry.lower_left[1], self.geometry.upper_left[1], self.N_bc)
        x_di = np.stack((np.zeros(di_y.shape), di_y), axis=1)

        # neumann points:
        ne_y1 = np.random.uniform(self.geometry.lower_right[1], self.geometry.upper_right[1], self.N_bc)
        x_ne1 = np.stack((np.ones(ne_y1.shape) * self.geometry.lower_right[0], ne_y1), axis=1)
        
        ne_x2 = np.random.uniform(self.geometry.lower_left[0], self.geometry.upper_right[0], self.N_bc)
        ne_y2 = self.geometry.y_lower(ne_x2)
        x_ne2 = np.stack((ne_x2, ne_y2), axis=1)
        
        ne_x3 = np.random.uniform(self.geometry.lower_left[0], self.geometry.upper_right[0], self.N_bc)
        ne_y3 = self.geometry.y_upper(ne_x3)
        x_ne3 = np.stack((ne_x3, ne_y3), axis=1)
        
        x_ne = [x_ne1]#, x_n2, x_n3]

        x_di_original = [torch.tensor(x_di, dtype=torch.float, requires_grad=True, device=self.device)]
        x_ne_original = [torch.tensor(x, dtype=torch.float, requires_grad=True, device=self.device) for x in x_ne]

        x_di_transformed = [self.x_transform(x, tensor=1) for x in x_di_original]
        x_ne_transformed = [self.x_transform(x, tensor=1) for x in x_ne_original]
        
        return x_di_original, x_ne_original, x_di_transformed, x_ne_transformed
    

