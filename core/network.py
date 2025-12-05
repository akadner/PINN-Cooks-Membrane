import torch
import torch.nn as nn
from config.config import NetworkConfig

class PINN(nn.Module):
    """
    Physics-Informed Neural Network base class.
    
    Implements a feedforward network with customizable architecture.
    """
    
    def __init__(self, config: NetworkConfig):
        super(PINN, self).__init__()
        
        self.input_dim = config.input_dim
        self.output_dim = config.output_dim
        self.hidden_layers = config.hidden_layers
        self.activation = self._get_activation(config.activation)
        
        # Build network
        self.network = self._build_network()
        
        # Initialize weights
        self._initialize_weights()
    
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
        """Forward pass"""
        return self.network(x)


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
