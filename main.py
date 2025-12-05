from config import Config
from core import PINN, LinearElastic, Elasticity2DLoss
from data import QuadrilateralDomain, DomainSampler
from training import Trainer, LoggingCallback, CheckpointCallback
from evaluation import evaluate_model, plot_solution, plot_loss_history
from utils import set_seed, get_device
from pathlib import Path

def main():
    # Setup
    set_seed(42)
    device = get_device()
    
    # Configuration (all parameters in one place!)
    config = Config()
    # config.training.epochs = 5000
    # config.physics.E = 1.0
    # config.physics.nu = 0.3
    # config.geometry.Lx = 1.0
    # config.geometry.Ly = 1.0
    
    # Create output directory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(exist_ok=True)
    config.save(output_dir / "config.json")
    
    # Initialize components
    model = PINN(
        input_dim=config.network.input_dim,
        hidden_layers=config.network.hidden_layers,
        output_dim=config.network.output_dim
    ).to(device)
    
    geometry = QuadrilateralDomain(geometry=config.geometry, device=device)
    sampler = DomainSampler(geometry, device=device)
    
    constitutive = LinearElastic(
        E=config.physics.E,
        nu=config.physics.nu,
        problem_type=config.physics.problem_type
    )
    
    loss_computer = Elasticity2DLoss(
        constitutive,
        w_equation=config.training.w_equation,
        w_boundary=config.training.w_boundary
    )
    
    # Callbacks
    callbacks = [
        LoggingCallback(log_every=500),
        CheckpointCallback(save_dir=output_dir, save_every=1000)
    ]
    
    # Train
    trainer = Trainer(model, loss_computer, sampler, config, 
                     callbacks=callbacks, device=device)
    history = trainer.train()
    
    # Evaluate
    x_test = sampler.sample_domain(1000)
    prediction = evaluate_model(model, x_test, device=device)
    
    # Visualize
    x_np = x_test[:, 0].detach().cpu().numpy()
    y_np = x_test[:, 1].detach().cpu().numpy()
    u_np = prediction.detach().cpu().numpy()
    
    plot_solution(x_np, y_np, u_np, 
                 title="PINN Solution",
                 save_path=output_dir / "solution.png")
    
    plot_loss_history(history, 
                     save_path=output_dir / "loss_history.png")
    
    print(f"\n{'='*70}")
    print(f"Training complete! Results saved to: {output_dir}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()