import torch
from pathlib import Path

def save_checkpoint(model, optimizer, config, history, filepath):
    """Save complete checkpoint"""
    checkpoint = {
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'config': config.__dict__,
        'history': history
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")

def load_checkpoint(filepath, device='cpu'):
    """Load checkpoint"""
    checkpoint = torch.load(filepath, map_location=device)
    print(f"Checkpoint loaded: {filepath}")
    return checkpoint