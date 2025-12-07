import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import numpy as np

def plot_displacement_components(x, y, u, output_dir, prefix="displacement"):
    ux = u[:, 0] if u.ndim > 1 else u.flatten()
    uy = u[:, 1] if u.ndim > 1 and u.shape[1] >= 2 else np.zeros_like(ux)
    u_mag = np.sqrt(ux**2 + uy**2)
    
    x_flat = x.flatten()
    y_flat = y.flatten()
    triang = Triangulation(x_flat, y_flat)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    contour = ax.tricontourf(triang, ux, levels=20, cmap='RdBu_r')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_title('Displacement Component ux', fontsize=14)
    ax.set_aspect('equal')
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('ux', fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{prefix}_ux.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    contour = ax.tricontourf(triang, uy, levels=20, cmap='RdBu_r')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_title('Displacement Component uy', fontsize=14)
    ax.set_aspect('equal')
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('uy', fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{prefix}_uy.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    contour = ax.tricontourf(triang, u_mag, levels=20, cmap='viridis')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_title('Displacement Magnitude', fontsize=14)
    ax.set_aspect('equal')
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('|u|', fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{prefix}_magnitude.png", dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_solution(x, y, u, title="Solution", save_path=None):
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
    plt.close(fig)

def plot_loss_history(history, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    for key in ['total', 'equation', 'boundary']:
        if key in history and len(history[key]) > 0:
            ax.semilogy(history[key], label=key.capitalize(), linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss History', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
