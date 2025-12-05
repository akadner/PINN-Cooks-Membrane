import json
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Dict, Any
import numpy as np

@dataclass
class NetworkConfig:
    """Neural network architecture configuration"""
    input_dim: int = 2
    hidden_layers: List[int] = field(default_factory=lambda: [64, 64, 64])
    output_dim: int = 2
    activation: str = "tanh"

@dataclass
class PhysicsConfig:
    """Physics/material parameters"""
    # Material properties (example: elasticity)
    E: float = 1.0              # Young's modulus
    nu: float = 0.499999975     # Poisson's ratio
    
    # Problem type
    problem_type: str = "plane_stress"  # or "plane_strain"
    
    # Constitutive model
    constitutive_model: str = "linear_elastic"

@dataclass
class GeometryConfig:
    """Domain geometry configuration"""
    # Geometric dimensions
        
    lower_left = np.array([0., 0.])
    lower_right = np.array([48, 44])
    upper_right = np.array([48, 60])
    upper_left = np.array([0., 44])

    # Boundary definitions
    boundary_types: dict = None
    
    def __post_init__(self):
        if self.boundary_types is None:
            self.boundary_types = {
                'left': 'dirichlet',
                'right': 'neumann',
                'top': 'free',
                'bottom': 'free'
            }

@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    epochs: int = 5000
    learning_rate: float = 1e-3
    lr_scheduler: str = "step"
    lr_step_size: int = 1000
    lr_gamma: float = 0.8
    
    # Sampling
    n_domain: int = 2000
    n_boundary: int = 200
    resample_every: int = 250
    
    # Loss weights
    w_equation: float = 1.0
    w_boundary: float = 10.0
    w_data: float = 0.0         # For data-driven terms
    
    # Optimizer
    optimizer: str = "adam"
    
    # Regularization
    use_adaptive_weights: bool = False

@dataclass
class ReferenceConfig:
    fem_dir: str = "C:\\courses\\CompMechanics\\Membrane2\\Cooks_Membrane2\\alice_membrane"
    coords_file: str = "coords_CPE4H_16.txt"
    disp_file: str = "u_CPE4H_16.txt"
    scale: float = 1.0   # optional scaling factor for displacements
    

@dataclass
class Config:
    """Main configuration container"""
    network: NetworkConfig = field(default_factory=NetworkConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    output_dir: str = "results"

    def save(self, filepath: str):
        """Save configuration to JSON"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = {
            'network': asdict(self.network),
            'physics': asdict(self.physics),
            'geometry': asdict(self.geometry),
            'training': asdict(self.training),
            'output_dir': self.output_dir,
            'save_interval': self.save_interval,
            'reference_value': self.reference_value
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=4)
    
    @classmethod
    def load(cls, filepath: str):
        """Load configuration from JSON"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        config = cls()
        config.network = NetworkConfig(**config_dict['network'])
        config.physics = PhysicsConfig(**config_dict['physics'])
        config.geometry = GeometryConfig(**config_dict['geometry'])
        config.training = TrainingConfig(**config_dict['training'])
        config.reference = ReferenceConfig(**config_dict['reference'])
        config.output_dir = config_dict['output_dir']
        
        return config