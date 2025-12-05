import torch
import numpy as np

def compute_error(prediction, reference, metric='l2'):
    """Compute error between prediction and reference"""
    if metric == 'l2':
        return torch.sqrt(torch.mean((prediction - reference)**2)).item()
    elif metric == 'relative':
        return (torch.norm(prediction - reference) / torch.norm(reference)).item()
    else:
        raise ValueError(f"Unknown metric: {metric}")

def evaluate_model(model, x_test, y_test=None, device='cpu'):
    """Evaluate model on test points"""
    model.eval()
    with torch.no_grad():
        prediction = model(x_test)
    
    if y_test is not None:
        error = compute_error(prediction, y_test)
        print(f"Test Error (L2): {error:.6e}")
        return prediction, error
    
    return prediction