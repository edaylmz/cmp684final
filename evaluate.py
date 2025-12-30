"""
Evaluation Module for Energy Forecasting Models

Computes metrics, generates visualizations, and creates explainability reports.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional
import os

from models import SimpleKAN, MLP

# Set seeds
SEED = 42
np.random.seed(SEED)


def compute_metrics(y_true: np.ndarray, 
                    y_pred: np.ndarray,
                    scaler=None) -> Dict[str, float]:
    """
    Compute regression metrics.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        scaler: Optional scaler to inverse transform values
    
    Returns:
        Dictionary with RMSE, MAE, R² scores
    """
    if scaler is not None:
        y_true = scaler.inverse_transform(y_true)
        y_pred = scaler.inverse_transform(y_pred)
    
    metrics = {}
    
    # Overall metrics
    metrics['RMSE'] = np.sqrt(mean_squared_error(y_true, y_pred))
    metrics['MAE'] = mean_absolute_error(y_true, y_pred)
    metrics['R2'] = r2_score(y_true, y_pred)
    
    # Per-output metrics (if multi-output)
    if y_true.ndim > 1 and y_true.shape[1] > 1:
        for i in range(y_true.shape[1]):
            metrics[f'RMSE_Y{i+1}'] = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
            metrics[f'MAE_Y{i+1}'] = mean_absolute_error(y_true[:, i], y_pred[:, i])
            metrics[f'R2_Y{i+1}'] = r2_score(y_true[:, i], y_pred[:, i])
    
    return metrics


def evaluate_model(model: nn.Module,
                   test_loader,
                   device: str = 'cpu',
                   scaler=None) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """
    Evaluate model on test set.
    
    Args:
        model: Trained model
        test_loader: Test DataLoader
        device: Device
        scaler: Optional scaler for inverse transform
    
    Returns:
        Tuple of (metrics dict, y_true, y_pred)
    """
    model.eval()
    model = model.to(device)
    
    y_true_list = []
    y_pred_list = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_pred = model(X_batch)
            
            y_true_list.append(y_batch.numpy())
            y_pred_list.append(y_pred.cpu().numpy())
    
    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)
    
    metrics = compute_metrics(y_true, y_pred, scaler)
    
    return metrics, y_true, y_pred


def permutation_feature_importance(model: nn.Module,
                                   X: np.ndarray,
                                   y: np.ndarray,
                                   feature_names: List[str],
                                   n_repeats: int = 10,
                                   device: str = 'cpu') -> Dict[str, float]:
    """
    Compute Permutation Feature Importance.
    
    Args:
        model: Trained model
        X: Input features
        y: Target values
        feature_names: List of feature names
        n_repeats: Number of permutation repeats
        device: Device
    
    Returns:
        Dictionary mapping feature names to importance scores
    """
    model.eval()
    model = model.to(device)
    
    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.FloatTensor(y).to(device)
    
    # Baseline score
    with torch.no_grad():
        y_pred = model(X_tensor)
        baseline_mse = nn.MSELoss()(y_pred, y_tensor).item()
    
    importances = {}
    
    for i, name in enumerate(feature_names):
        mse_increases = []
        
        for _ in range(n_repeats):
            # Shuffle feature i
            X_permuted = X.copy()
            np.random.shuffle(X_permuted[:, i])
            X_permuted_tensor = torch.FloatTensor(X_permuted).to(device)
            
            with torch.no_grad():
                y_pred_permuted = model(X_permuted_tensor)
                permuted_mse = nn.MSELoss()(y_pred_permuted, y_tensor).item()
            
            mse_increases.append(permuted_mse - baseline_mse)
        
        importances[name] = np.mean(mse_increases)
    
    # Normalize
    total = sum(max(0, v) for v in importances.values())
    if total > 0:
        importances = {k: max(0, v) / total for k, v in importances.items()}
    
    return importances


def partial_dependence(model: nn.Module,
                       X: np.ndarray,
                       feature_idx: int,
                       grid_resolution: int = 50,
                       device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Partial Dependence for a feature.
    
    Args:
        model: Trained model
        X: Input features
        feature_idx: Index of feature to analyze
        grid_resolution: Number of grid points
        device: Device
    
    Returns:
        Tuple of (grid values, average predictions)
    """
    model.eval()
    model = model.to(device)
    
    # Create grid
    feature_values = X[:, feature_idx]
    grid = np.linspace(feature_values.min(), feature_values.max(), grid_resolution)
    
    avg_predictions = []
    
    for val in grid:
        X_modified = X.copy()
        X_modified[:, feature_idx] = val
        X_tensor = torch.FloatTensor(X_modified).to(device)
        
        with torch.no_grad():
            y_pred = model(X_tensor)
        
        avg_predictions.append(y_pred.cpu().numpy().mean(axis=0))
    
    return grid, np.array(avg_predictions)


def plot_univariate_functions(model: SimpleKAN,
                              feature_names: List[str],
                              output_names: List[str],
                              save_path: str = None):
    """
    Plot learned univariate functions g_i(x_i) from KAN model.
    
    Args:
        model: Trained SimpleKAN model
        feature_names: List of feature names
        output_names: List of output names (required, no default)
        save_path: Path to save figure
    """
    n_inputs = model.input_dim
    n_outputs = model.output_dim
    
    # Ensure output_names matches model outputs
    if len(output_names) != n_outputs:
        output_names = [f'Output {i+1}' for i in range(n_outputs)]
    
    fig, axes = plt.subplots(n_outputs, n_inputs, figsize=(3*n_inputs, 3*n_outputs))
    if n_outputs == 1:
        axes = axes.reshape(1, -1)
    if n_inputs == 1:
        axes = axes.reshape(-1, 1)
    
    for out_idx in range(n_outputs):
        for in_idx in range(n_inputs):
            ax = axes[out_idx, in_idx]
            
            func = model.get_univariate_function(in_idx, out_idx)
            x, y = func.get_function_values()
            
            ax.plot(x, y, 'b-', linewidth=2)
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel(feature_names[in_idx], fontsize=8)
            
            if in_idx == 0:
                ax.set_ylabel(f'{output_names[out_idx]}', fontsize=8)
            
            ax.grid(True, alpha=0.3)
    
    plt.suptitle('Learned Univariate Functions g_i(x_i)', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_partial_dependence(model: nn.Module,
                            X: np.ndarray,
                            feature_names: List[str],
                            output_names: List[str],
                            device: str = 'cpu',
                            save_path: str = None):
    """
    Plot Partial Dependence Plots for all features.
    
    Args:
        model: Trained model
        X: Input features
        feature_names: List of feature names
        output_names: List of output names (required, no default)
        device: Device
        save_path: Path to save figure
    """
    n_features = len(feature_names)
    n_outputs = len(output_names)
    
    fig, axes = plt.subplots(n_outputs, n_features, figsize=(3*n_features, 3*n_outputs))
    if n_outputs == 1:
        axes = axes.reshape(1, -1)
    if n_features == 1:
        axes = axes.reshape(-1, 1)
    
    for i, name in enumerate(feature_names):
        grid, pdp = partial_dependence(model, X, i, device=device)
        
        for out_idx in range(n_outputs):
            ax = axes[out_idx, i]
            ax.plot(grid, pdp[:, out_idx], 'b-', linewidth=2)
            ax.set_xlabel(name, fontsize=8)
            ax.grid(True, alpha=0.3)
            
            if i == 0:
                ax.set_ylabel(f'{output_names[out_idx]}', fontsize=8)
    
    plt.suptitle('Partial Dependence Plots', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_feature_importance(importances: Dict[str, float],
                            title: str = 'Feature Importance',
                            save_path: str = None):
    """
    Plot feature importance bar chart.
    
    Args:
        importances: Dictionary of feature importances
        title: Plot title
        save_path: Path to save figure
    """
    # Sort by importance
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    names, values = zip(*sorted_items)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, values, color='steelblue')
    ax.set_xlabel('Importance')
    ax.set_title(title)
    ax.invert_yaxis()
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{val:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_predictions(y_true: np.ndarray,
                     y_pred: np.ndarray,
                     output_names: List[str],
                     save_path: str = None):
    """
    Plot predicted vs actual values.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        output_names: List of output names (required)
        save_path: Path to save figure
    """
    n_outputs = y_true.shape[1] if y_true.ndim > 1 else 1
    
    # Ensure output_names matches data
    if len(output_names) != n_outputs:
        output_names = [f'Y{i+1}' for i in range(n_outputs)]
    
    fig, axes = plt.subplots(1, n_outputs, figsize=(6*n_outputs, 5))
    if n_outputs == 1:
        axes = [axes]
    
    for i, (ax, name) in enumerate(zip(axes, output_names)):
        y_t = y_true[:, i] if y_true.ndim > 1 else y_true
        y_p = y_pred[:, i] if y_pred.ndim > 1 else y_pred
        
        ax.scatter(y_t, y_p, alpha=0.5, edgecolors='none')
        
        # Perfect prediction line
        min_val = min(y_t.min(), y_p.min())
        max_val = max(y_t.max(), y_p.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        
        ax.set_xlabel(f'Actual {name}')
        ax.set_ylabel(f'Predicted {name}')
        ax.set_title(f'{name}: R² = {r2_score(y_t, y_p):.4f}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_training_history(history: Dict,
                          title: str = 'Training History',
                          save_path: str = None):
    """
    Plot training and validation loss curves.
    
    Args:
        history: Training history dictionary
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (MSE)')
    ax.set_title(title)
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def generate_explainability_report(model: nn.Module,
                                   X: np.ndarray,
                                   y: np.ndarray,
                                   feature_names: List[str],
                                   output_names: List[str],
                                   model_name: str = 'Model',
                                   save_dir: str = 'results',
                                   device: str = 'cpu'):
    """
    Generate comprehensive explainability report.
    
    Args:
        model: Trained model
        X: Test features
        y: Test targets
        feature_names: Feature names
        output_names: Output names
        model_name: Name for the model
        save_dir: Directory to save results
        device: Device
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"EXPLAINABILITY REPORT: {model_name}")
    print('='*60)
    
    # 1. Feature Importance
    print("\n1. Computing Permutation Feature Importance...")
    importances = permutation_feature_importance(model, X, y, feature_names, device=device)
    
    print("\nFeature Importance Ranking:")
    for rank, (name, imp) in enumerate(sorted(importances.items(), key=lambda x: x[1], reverse=True), 1):
        print(f"  {rank}. {name}: {imp:.4f}")
    
    plot_feature_importance(importances, 
                           title=f'{model_name} - Feature Importance',
                           save_path=os.path.join(save_dir, f'{model_name}_feature_importance.png'))
    
    # 2. Partial Dependence Plots
    print("\n2. Generating Partial Dependence Plots...")
    plot_partial_dependence(model, X, feature_names, output_names, device,
                           save_path=os.path.join(save_dir, f'{model_name}_pdp.png'))
    
    # 3. Univariate Functions (for KAN only)
    if isinstance(model, SimpleKAN):
        print("\n3. Visualizing Learned Univariate Functions...")
        plot_univariate_functions(model, feature_names, output_names,
                                 save_path=os.path.join(save_dir, f'{model_name}_univariate_functions.png'))
    
    print(f"\n{'='*60}")
    print("Report generation complete!")
    print(f"Results saved to: {save_dir}")
    print('='*60)


if __name__ == '__main__':
    from data_loader import load_data, preprocess_data, create_dataloaders, get_feature_names, get_target_names
    from models import SimpleKAN
    
    print("Loading data...")
    X, y, _, _ = load_data()
    data = preprocess_data(X, y)
    loaders = create_dataloaders(data)
    
    feature_names = get_feature_names()
    target_names = get_target_names()
    
    print("\nTesting evaluation with untrained model...")
    model = SimpleKAN(input_dim=8, output_dim=2)
    
    metrics, y_true, y_pred = evaluate_model(model, loaders['test'])
    print("\nMetrics:", metrics)
    
    print("\nGenerating explainability report...")
    generate_explainability_report(
        model, 
        data['X_test'], 
        data['y_test'],
        feature_names,
        target_names,
        model_name='SimpleKAN_test',
        save_dir='results'
    )
