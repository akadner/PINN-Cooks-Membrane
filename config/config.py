"""
Configuration for Cook's Membrane PINN

Network: 4 hidden layers with 64 neurons each
Material: E=1.0, nu=0.499999975 (nearly incompressible), plane stress
Training: Adam optimizer with optional L-BFGS refinement
Loss weights: PDE=1.0, BC=10.0, FEM=1.0
FEM data: 16-element mesh (coarser but still accurate)
"""

import json
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List
import numpy as np

@dataclass
class NetworkConfig:
    input_dim: int = 2
    hidden_layers: List[int] = field(default_factory=lambda: [64, 64, 64, 64])
    output_dim: int = 2
    activation: str = "tanh"

@dataclass
class PhysicsConfig:
    E: float = 1.0
    nu: float = 0.499999975
    problem_type: str = "plane_stress"
    constitutive_model: str = "linear_elastic"
    f_x: float = 0.0
    f_y: float = 0.0

@dataclass
class GeometryConfig:
    lower_left = np.array([0., 0.])
    lower_right = np.array([48, 44])
    upper_right = np.array([48, 60])
    upper_left = np.array([0., 44])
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
    epochs: int = 8000
    learning_rate: float = 1e-3
    lr_scheduler: str = "step"
    lr_step_size: int = 2000
    lr_gamma: float = 0.5
    
    n_domain: int = 2000
    n_boundary: int = 200
    resample_every: int = 500
    
    w_equation: float = 1.0
    w_boundary: float = 10.0
    w_data: float = 1.0
    
    optimizer: str = "adam"
    use_lbfgs: bool = False
    lbfgs_iterations: int = 500
    lbfgs_lr: float = 0.5
    
    use_fem_pretraining: bool = True
    fem_pretrain_epochs: int = 1000
    fem_pretrain_lr: float = 1e-3

@dataclass
class ReferenceConfig:
    fem_dir: str = "."
    coords_file: str = "coords_CPE4H_16.txt"
    disp_file: str = "u_CPE4H_16.txt"
    scale: float = 1.0

@dataclass
class Config:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    output_dir: str = "results"

    def save(self, filepath: str):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = {
            'network': asdict(self.network),
            'physics': asdict(self.physics),
            'geometry': asdict(self.geometry),
            'training': asdict(self.training),
            'reference': asdict(self.reference),
            'output_dir': self.output_dir
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=4)

    @classmethod
    def load(cls, filepath: str):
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
