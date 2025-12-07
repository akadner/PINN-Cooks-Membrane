"""
Neural network architectures for Physics-Informed Neural Networks (PINNs).

This module provides network architectures for displacement field prediction
in elasticity problems, with optional data-driven initialization from FEM results.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from config.config import NetworkConfig, ReferenceConfig


class PINN(nn.Module):
    """
    Physics-Informed Neural Network for displacement field prediction.

    Features:
    - Customizable architecture (depth, width, activation)
    - Multiple initialization strategies
    - Input/output normalization for better conditioning
    - Optional pretraining on FEM data
    """

    def __init__(
        self,
        config: NetworkConfig,
        reference_config: Optional[ReferenceConfig] = None,
        use_normalization: bool = True
    ):
        """
        Initialize PINN.

        Args:
            config: Network architecture configuration
            reference_config: Optional FEM reference data config for initialization
            use_normalization: Whether to normalize inputs/outputs
        """
        super(PINN, self).__init__()

        self.input_dim = config.input_dim
        self.output_dim = config.output_dim
        self.hidden_layers = config.hidden_layers
        self.activation = self._get_activation(config.activation)
        self.use_normalization = use_normalization

        # Input/output normalization parameters (learned from data)
        self.register_buffer('x_mean', torch.zeros(self.input_dim))
        self.register_buffer('x_std', torch.ones(self.input_dim))
        self.register_buffer('u_mean', torch.zeros(self.output_dim))
        self.register_buffer('u_std', torch.ones(self.output_dim))

        # Build network
        self.network = self._build_network()

        # Initialize weights
        self._initialize_weights()

        # Load FEM data if provided
        if reference_config is not None:
            self.load_fem_reference_data(reference_config)
    
    def _get_activation(self, activation: str):
        """Get activation function"""
        activations = {
            'tanh': nn.Tanh(),
            'relu': nn.ReLU(),
            'sigmoid': nn.Sigmoid(),
            'swish': nn.SiLU(),
            'gelu': nn.GELU()
        }
        return activations.get(activation.lower(), nn.Tanh())
    
    def _build_network(self):
        """Build feedforward network"""
        layers = []
        
        # Input layer
        layers.append(nn.Linear(self.input_dim, self.hidden_layers[0]))
        layers.append(self.activation)
        
        # Hidden layers
        for i in range(len(self.hidden_layers) - 1):
            layers.append(nn.Linear(self.hidden_layers[i], self.hidden_layers[i+1]))
            layers.append(self.activation)
        
        # Output layer
        layers.append(nn.Linear(self.hidden_layers[-1], self.output_dim))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Xavier initialization"""
        for m in self.network.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x: Input coordinates (N, input_dim)

        Returns:
            u: Predicted displacement (N, output_dim)
        """
        if self.use_normalization:
            # Normalize inputs
            x_norm = (x - self.x_mean) / (self.x_std + 1e-8)
            # Forward pass
            u_norm = self.network(x_norm)
            # Denormalize outputs
            u = u_norm * self.u_std + self.u_mean
            return u
        else:
            return self.network(x)

    def load_fem_reference_data(self, reference_config: ReferenceConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load FEM reference data from text files.

        Args:
            reference_config: Configuration with FEM file paths

        Returns:
            Tuple of (coords, displacements) as PyTorch tensors
        """
        import numpy as np
        from pathlib import Path

        # Construct file paths
        fem_dir = Path(reference_config.fem_dir)
        coords_path = fem_dir / reference_config.coords_file
        disp_path = fem_dir / reference_config.disp_file

        # Load data
        try:
            coords = np.loadtxt(coords_path)
            displacements = np.loadtxt(disp_path)

            # Apply scaling if specified
            if reference_config.scale != 1.0:
                displacements = displacements * reference_config.scale

            # Convert to tensors
            coords_tensor = torch.tensor(coords, dtype=torch.float32)
            disp_tensor = torch.tensor(displacements, dtype=torch.float32)

            # Compute normalization statistics
            if self.use_normalization:
                self.x_mean = coords_tensor.mean(dim=0)
                self.x_std = coords_tensor.std(dim=0)
                self.u_mean = disp_tensor.mean(dim=0)
                self.u_std = disp_tensor.std(dim=0)

                print(f"Normalization statistics computed from FEM data:")
                print(f"  Coords: mean={self.x_mean.numpy()}, std={self.x_std.numpy()}")
                print(f"  Displ:  mean={self.u_mean.numpy()}, std={self.u_std.numpy()}")

            print(f"Loaded FEM reference data:")
            print(f"  Coordinates: {coords_tensor.shape} from {coords_path.name}")
            print(f"  Displacements: {disp_tensor.shape} from {disp_path.name}")

            return coords_tensor, disp_tensor

        except FileNotFoundError as e:
            print(f"Warning: FEM reference file not found: {e}")
            print(f"  Looked in: {fem_dir}")
            return None, None
        except Exception as e:
            print(f"Error loading FEM reference data: {e}")
            return None, None

    def pretrain_on_fem_data(
        self,
        coords: torch.Tensor,
        displacements: torch.Tensor,
        epochs: int = 1000,
        lr: float = 1e-3,
        batch_size: Optional[int] = None
    ):
        """
        Pretrain the network on FEM reference data.

        This provides a good initialization before physics-based training.

        Args:
            coords: FEM node coordinates (N, 2)
            displacements: FEM displacements (N, 2)
            epochs: Number of pretraining epochs
            lr: Learning rate for pretraining
            batch_size: Batch size (None = full batch)
        """
        if coords is None or displacements is None:
            print("No FEM data available for pretraining")
            return

        print(f"\nPretraining on FEM data for {epochs} epochs...")

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()

        n_samples = coords.shape[0]
        if batch_size is None:
            batch_size = n_samples

        for epoch in range(epochs):
            # Shuffle data
            perm = torch.randperm(n_samples)
            coords_shuffled = coords[perm]
            disp_shuffled = displacements[perm]

            epoch_loss = 0.0
            n_batches = (n_samples + batch_size - 1) // batch_size

            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, n_samples)

                batch_coords = coords_shuffled[start_idx:end_idx]
                batch_disp = disp_shuffled[start_idx:end_idx]

                # Forward pass
                pred_disp = self(batch_coords)
                loss = criterion(pred_disp, batch_disp)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            if (epoch + 1) % 100 == 0 or epoch == 0:
                avg_loss = epoch_loss / n_batches
                print(f"  Epoch {epoch+1}/{epochs}: Loss = {avg_loss:.6e}")

        print("Pretraining complete!")

    def get_num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MixedPINN(nn.Module):
    """
    Mixed formulation PINN (u-p formulation for incompressible problems).
    
    Uses separate networks for primary variables (u) and auxiliary variables (p).
    """
    
    def __init__(self, config_u: NetworkConfig, config_p: NetworkConfig):
        super(MixedPINN, self).__init__()
        
        self.u_net = PINN(config_u)
        self.p_net = PINN(config_p)
    
    def forward(self, x):
        """
        Forward pass for mixed formulation.
        
        Returns:
            u: Primary variable (e.g., displacement)
            p: Auxiliary variable (e.g., pressure)
        """
        u = self.u_net(x)
        p = self.p_net(x)
        return u, p
