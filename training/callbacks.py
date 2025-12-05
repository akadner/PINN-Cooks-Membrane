import torch
from pathlib import Path

class Callback():
    def on_train_begin(self, trainer): pass
    def on_epoch_end(self, trainer, loss_dict): pass
    def on_train_end(self, trainer): pass

class LoggingCallback(Callback):
    def __init__(self, log_every=500):
        self.log_every = log_every
    
    def on_epoch_end(self, trainer, loss_dict):
        if trainer.current_epoch % self.log_every == 0:
            print(f"Epoch {trainer.current_epoch:5d} | "
                  f"Total: {loss_dict['total']:.6e} | "
                  f"Eq: {loss_dict['equation']:.6e} | "
                  f"BC: {loss_dict['boundary']:.6e}")

class CheckpointCallback(Callback):
    def __init__(self, save_dir, save_every=1000):
        self.save_dir = Path(save_dir)
        self.save_every = save_every
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def on_epoch_end(self, trainer, loss_dict):
        if trainer.current_epoch % self.save_every == 0:
            torch.save(
                trainer.model.state_dict(),
                self.save_dir / f"model_epoch_{trainer.current_epoch}.pth"
            )
    
    def on_train_end(self, trainer):
        torch.save(trainer.model.state_dict(), 
                  self.save_dir / "model_final.pth")
        print(f"Model saved to {self.save_dir / 'model_final.pth'}")