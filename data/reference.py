import numpy as np
import torch
from pathlib import Path

class ReferenceDataLoader:
    def __init__(self, fem_dir, device='cpu'):
        self.fem_dir = Path(fem_dir)
        self.device = device
    
    def load_fem_data(self, coords_file, disp_file, scale=1.0):
        """
        Load FEM data from CSV files
        CPE4H: 2D plain strain, quad elements, mesh size of 16 elements along each side of the panel
        """
        coords = np.loadtxt(self.fem_dir / coords_file, delimiter=',')
        disps = np.loadtxt(self.fem_dir / disp_file, delimiter=',')
        
        x_fem = torch.tensor(coords[:, 0:1], dtype=torch.float32, device=self.device)
        y_fem = torch.tensor(coords[:, 1:2], dtype=torch.float32, device=self.device)
        u_x_fem = torch.tensor(disps[:, 0:1] * scale, dtype=torch.float32, device=self.device)
        u_y_fem = torch.tensor(disps[:, 1:2] * scale, dtype=torch.float32, device=self.device)

        print(f"Loaded {len(x_fem)} FEM reference points")
        return x_fem, y_fem, u_x_fem, u_y_fem