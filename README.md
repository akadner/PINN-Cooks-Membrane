# Cook's Membrane PINN Framework

A Physics-Informed Neural Network (PINN) implementation for solving Cook's membrane elasticity problem using PyTorch.

## Overview

This framework solves the 2D elasticity equations for Cook's membrane benchmark problem using a PINN implementation with:
- **Three-stage training**: FEM pretraining → Adam optimization → L-BFGS refinement
- **Proper boundary condition enforcement** with normal vectors
- **Mixed loss formulation** combining PDE, boundary, and FEM data terms
- **Comprehensive evaluation** against FEM reference solutions

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

**Required packages:**
- `torch>=2.0.0` - PyTorch for neural networks
- `numpy>=1.24.0` - Numerical computations
- `matplotlib>=3.7.0` - Visualization
- `scipy>=1.10.0` - Scientific computing
- `tqdm>=4.65.0` - Progress bars

## Quick Start

### 1. Basic Training

Run the finalized (corrected) pipeline with default settings:

```bash
python run_corrected_pipeline.py
```

### 2. Custom Training

```bash
# Custom epochs and output directory
python run_corrected_pipeline.py --epochs 5000 --output_dir my_results

# Disable FEM pretraining
python run_corrected_pipeline.py --no_fem_pretraining --epochs 8000

# Custom sampling density
python run_corrected_pipeline.py --n_domain 4000 --n_boundary 400

# Disable L-BFGS refinement
python run_corrected_pipeline.py --no_lbfgs --epochs 10000
```

### 3. Diagnostic Testing

Verify the implementation with diagnostic tests:

```bash
# Run all diagnostic tests
python run_corrected_diagnostics.py --test all

# Test physics-only training
python run_corrected_diagnostics.py --test physics

# Test boundary conditions
python run_corrected_diagnostics.py --test bc_sanity --model_path results/model_final.pth
```

## Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--epochs` | 8000 | Number of Adam training epochs |
| `--lr` | 1e-3 | Learning rate |
| `--n_domain` | 2000 | Domain collocation points |
| `--n_boundary` | 200 | Boundary points |
| `--output_dir` | results | Output directory |
| `--use_fem_pretraining` | True | Enable FEM pretraining |
| `--fem_pretrain_epochs` | 1000 | FEM pretraining epochs |
| `--use_lbfgs` | True | Enable L-BFGS refinement |
| `--lbfgs_iterations` | 500 | L-BFGS iterations |

## Expected Results

You should achieve:

- **Tip displacement**: 14-18 (positive, upward)
- **Tip error**: < 15% vs Richardson extrapolation (16.43)
- **PDE loss**: < 1e-3 (well-satisfied physics)
- **BC loss**: < 1e-2 (proper boundary enforcement)
- **Global L2 error**: < 30% vs FEM reference

## Output Files

After training, the following files are generated in the output directory:

```
results/
├── config.json                    # Training configuration
├── model_final.pth                # Trained model weights
├── displacement_ux.png            # X-displacement field
├── displacement_uy.png            # Y-displacement field  
├── displacement_magnitude.png     # Displacement magnitude
├── loss_history.png              # Training loss curves
└── fem_metrics.json              # FEM comparison metrics
```

## Framework Structure

```
├── config/                 # Configuration management
│   └── config.py          # Training/physics parameters
├── core/                  # Neural network and physics
│   ├── network.py         # PINN architecture
│   ├── physics.py         # Constitutive laws
│   └── loss_corrected.py  # Loss computation 
├── data/                  # Geometry and sampling
│   ├── geometry.py        # Cook's membrane geometry
│   └── sampling_corrected.py  # Point sampling
├── training/              # Training algorithms
│   └── trainer_corrected.py   # Training loop
├── evaluation/            # Metrics and visualization
│   ├── metrics.py         # Error computation
│   ├── visualization.py   # Plotting functions
│   └── fem_metrics.py     # FEM comparison
└── utils/                 # Utilities
    └── helpers.py         # Device/seed management
```

## Problem Setup

**Cook's Membrane Geometry:**
- Quadrilateral domain: (0,0) → (48,44) → (48,60) → (0,44)
- **Left edge**: Fixed (u = 0)
- **Right edge**: Shear traction (τ = 6.25)
- **Top/bottom**: Free boundaries

**Material Properties:**
- Young's modulus: E = 1.0
- Poisson's ratio: ν = 0.499999975 (nearly incompressible)
- Problem type: Plane stress

## Three-Stage Training

1. **FEM Pretraining** (1000 epochs)
   - Pure supervised learning on FEM data
   - Provides good initialization

2. **Adam Physics Training** (8000 epochs)
   - Combined PDE + boundary + FEM losses
   - Learns physics while staying anchored to data

3. **L-BFGS Refinement** (500 iterations)
   - Physics-only fine-tuning
   - Achieves high precision solution

## Troubleshooting

**Common Issues:**

1. **High boundary loss**: Check normal vector computation in sampling
2. **Oscillating loss**: Reduce resampling frequency or learning rate
3. **Poor convergence**: Enable FEM pretraining and L-BFGS refinement

**Verification:**
```bash
# Quick diagnostic test
python run_corrected_diagnostics.py --test physics
```

## Citation

If you use this framework, please cite:
```
Cook's Membrane PINN Framework
Physics-Informed Neural Networks for 2D Elasticity
```