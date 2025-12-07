import numpy as np
import torch

class DomainSampler:
    """Boundary sampling, normals, and coordinate transforms for Cook's membrane."""

    def __init__(self, geometry, device='cpu', N=4096, N_bc=64):
        self.geometry = geometry
        self.device = device
        self.N = N
        self.N_bc = N_bc

    def x_transform(self, x_phys: torch.Tensor) -> torch.Tensor:
        """Map physical coordinates to normalized [-1, 1] x [-1, 1]."""
        x = x_phys[:, 0]
        y = x_phys[:, 1]

        x_min = self.geometry.x_min
        x_max = self.geometry.x_max

        x_norm = 2.0 * (x - x_min) / (x_max - x_min) - 1.0

        y_lower = self.geometry.y_lower(x)
        y_upper = self.geometry.y_upper(x)
        y_norm = 2.0 * (y - y_lower) / (y_upper - y_lower + 1e-8) - 1.0

        return torch.stack((x_norm, y_norm), dim=1)

    def sample_collocation_points(self, n_points: int = None, adaptive: bool = False):
        """Uniform sampling of collocation points in the domain."""
        if n_points is None:
            n_points = self.N

        x_min = self.geometry.x_min
        x_max = self.geometry.x_max

        col_x = np.random.uniform(x_min, x_max, n_points)
        y_lower = self.geometry.y_lower(col_x)
        y_upper = self.geometry.y_upper(col_x)
        y_ratio = np.random.uniform(0.0, 1.0, n_points)
        col_y = y_lower + (y_upper - y_lower) * y_ratio

        x_col = np.stack((col_x, col_y), axis=1)

        x_phys = torch.tensor(
            x_col,
            dtype=torch.float32,
            device=self.device,
        )

        x_norm = self.x_transform(x_phys)
        return x_phys, x_norm

    def sample_boundary(self, n_points_per_edge: int):
        """Sample boundary points with normalized coordinates."""
        boundaries_phys = {}

        # Left edge: x=0, y in [0, 44] - Clamped (Dirichlet)
        y_left = np.linspace(0.0, 44.0, n_points_per_edge)
        x_left = np.full_like(y_left, 0.0)
        left_phys = torch.tensor(
            np.stack([x_left, y_left], axis=1),
            dtype=torch.float32,
            device=self.device
        )
        boundaries_phys['left'] = left_phys

        # Right edge: x=48, y in [44, 60] - Loaded (Neumann)
        y_right = np.linspace(44.0, 60.0, n_points_per_edge)
        x_right = np.full_like(y_right, 48.0)
        right_phys = torch.tensor(
            np.stack([x_right, y_right], axis=1),
            dtype=torch.float32,
            device=self.device
        )
        boundaries_phys['right'] = right_phys

        # Bottom edge: y = (11/12)x - Free (Neumann)
        x_bottom = np.linspace(0.0, 48.0, n_points_per_edge)
        y_bottom = self.geometry.y_lower(x_bottom)
        bottom_phys = torch.tensor(
            np.stack([x_bottom, y_bottom], axis=1),
            dtype=torch.float32,
            device=self.device
        )
        boundaries_phys['bottom'] = bottom_phys

        # Top edge: y = x/3 + 44 - Free (Neumann)
        x_top = np.linspace(0.0, 48.0, n_points_per_edge)
        y_top = self.geometry.y_upper(x_top)
        top_phys = torch.tensor(
            np.stack([x_top, y_top], axis=1),
            dtype=torch.float32,
            device=self.device
        )
        boundaries_phys['top'] = top_phys

        boundaries_norm = {}
        for name, pts_phys in boundaries_phys.items():
            boundaries_norm[name] = self.x_transform(pts_phys)

        return boundaries_norm

    def get_boundary_normals(self, edge_name: str, n_points: int):
        """Compute outward unit normal vectors for each boundary."""
        if edge_name == 'left':
            normal = torch.tensor([[-1.0, 0.0]], device=self.device)
            return normal.repeat(n_points, 1)

        elif edge_name == 'right':
            normal = torch.tensor([[1.0, 0.0]], device=self.device)
            return normal.repeat(n_points, 1)

        elif edge_name == 'bottom':
            n_x = 11.0 / 12.0
            n_y = -1.0
            norm_factor = np.sqrt(n_x**2 + n_y**2)
            normal = torch.tensor([[n_x / norm_factor, n_y / norm_factor]], device=self.device)
            return normal.repeat(n_points, 1)

        elif edge_name == 'top':
            n_x = -1.0 / 3.0
            n_y = 1.0
            norm_factor = np.sqrt(n_x**2 + n_y**2)
            normal = torch.tensor([[n_x / norm_factor, n_y / norm_factor]], device=self.device)
            return normal.repeat(n_points, 1)

        else:
            raise ValueError(f"Unknown edge: {edge_name}")
