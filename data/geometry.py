import numpy as np
import torch
from torch.nn import Sequential, Linear
from config.config import Config

class QuadrilateralDomain:
    def __init__(self, geometry, device, N_bc=64):
        self.geometry = geometry
        self.device = device
        self.N_bc = N_bc

        # Standard Cook's membrane geometry
        self.x_min = 0.0
        self.x_max = 48.0

        # Boundary curves
        self.y_lower = lambda x: 11.0 * x / 12.0
        self.y_upper = lambda x: x / 3.0 + 44.0

    def is_inside(self, x, y):
        inside_x = (x >= self.x_min) & (x <= self.x_max)
        inside_y = (y >= self.y_lower(x)) & (y <= self.y_upper(x))
        return inside_x & inside_y
