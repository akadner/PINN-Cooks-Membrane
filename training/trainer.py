import torch
from typing import Dict, List, Optional
from tqdm import tqdm

class Trainer:
    """PINN training manager"""
    
    def __init__(self, model, loss_computer, sampler, config, 
                 callbacks=None, device='cpu'):
        self.model = model.to(device)
        self.loss_computer = loss_computer
        self.sampler = sampler
        self.config = config
        self.device = device
        self.callbacks = callbacks or []
        
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        self.history = {
            'total': [],
            'equation': [],
            'boundary': []
        }
        
        self.current_epoch = 0
    
    def _create_optimizer(self):
        opt_name = self.config.training.optimizer.lower()
        lr = self.config.training.learning_rate
        
        if opt_name == 'adam':
            return torch.optim.Adam(self.model.parameters(), lr=lr)
        elif opt_name == 'lbfgs':
            return torch.optim.LBFGS(self.model.parameters(), lr=lr, max_iter=20)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")
    
    def _create_scheduler(self):
        if self.config.training.lr_scheduler == 'step':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.training.lr_step_size,
                gamma=self.config.training.lr_gamma
            )
        return None
    
    def _trigger_callbacks(self, event: str, **kwargs):
        """Trigger callbacks at specific events"""
        for callback in self.callbacks:
            getattr(callback, event)(trainer=self, **kwargs)
    
    def train_epoch(self, x_domain, x_boundary, bc_data):
        """Single training epoch"""
        self.optimizer.zero_grad()
        
        loss, loss_dict = self.loss_computer.total_loss(
            self.model, x_domain, bc_data
        )
        
        loss.backward()
        self.optimizer.step()
        
        if self.scheduler:
            self.scheduler.step()
        
        return loss_dict
    
    def train(self):
        """Main training loop"""
        print(f"\n{'='*70}")
        print(f"Training PINN for {self.config.training.epochs} epochs")
        print(f"{'='*70}\n")
        
        self._trigger_callbacks('on_train_begin')
        
        for epoch in tqdm(range(self.config.training.epochs), desc="Training"):
            self.current_epoch = epoch
            
            # Resample collocation points
            if epoch % self.config.training.resample_every == 0:
                x_domain = self.sampler.sample_domain(
                    self.config.training.n_domain
                )
                x_boundary = self.sampler.sample_boundary(
                    self.config.training.n_boundary // 4
                )
            
            # Prepare BC data (example: fixed left edge)
            bc_data = {
                'left': {
                    'points': x_boundary['left'],
                    'type': self.config.geometry.boundary_types.get('left', 'free'),
                    'value': torch.zeros((x_boundary['left'].shape[0], 2), 
                                       device=self.device)
                }
            }
            
            # Training step
            loss_dict = self.train_epoch(x_domain, x_boundary, bc_data)
            
            # Record history
            for key in loss_dict:
                if key in self.history:
                    self.history[key].append(loss_dict[key])
            
            # Callbacks
            self._trigger_callbacks('on_epoch_end', loss_dict=loss_dict)
        
        self._trigger_callbacks('on_train_end')
        
        print(f"\nTraining completed!")
        return self.history