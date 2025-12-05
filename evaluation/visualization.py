import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import numpy as np

def plot_solution(x, y, u, title="Solution", save_path=None):
    """Plot solution field"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if u.ndim > 1 and u.shape[1] == 2:
        u_mag = np.sqrt(u[:, 0]**2 + u[:, 1]**2)
    else:
        u_mag = u.flatten()
    
    triang = Triangulation(x.flatten(), y.flatten())
    contour = ax.tricontourf(triang, u_mag, levels=20, cmap='viridis')
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(title)
    ax.set_aspect('equal')
    plt.colorbar(contour, ax=ax)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_loss_history(history, save_path=None):
    """Plot training loss history"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for key in ['total', 'equation', 'boundary']:
        if key in history:
            ax.semilogy(history[key], label=key.capitalize())
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss History')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()