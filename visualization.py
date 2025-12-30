"""
Visualization Module for KAN and MLP Experiments

This module provides clean, dynamic visualization functions for analyzing
model performance across different datasets (synt, synt_add, energy, energy2).

All functions are designed to work with any dataset configuration without
hardcoded assumptions.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import os

# Set consistent style
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3


# =============================================================================
# PLOT 1: TRAINING HISTORY
# Purpose: Shows how loss decreases over epochs during training.
#          Helps identify: convergence, overfitting, learning rate issues.
# =============================================================================
def plot_training_history(history: Dict, 
                          title: str,
                          save_path: str = None):
    """
    Plot training and validation loss over epochs.
    
    WHAT IT SHOWS:
    - Blue line: Training loss (how well model fits training data)
    - Red line: Validation loss (how well model generalizes)
    
    WHAT TO LOOK FOR:
    - Both lines decreasing = model is learning
    - Val loss >> Train loss = overfitting
    - Flat lines = model stuck or learning rate too small
    - Oscillating = learning rate too large
    
    Args:
        history: Dict with 'train_loss' and 'val_loss' lists
        title: Plot title (e.g., "MLP Training History")
        save_path: Where to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Train Loss')
    ax.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Val Loss')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (MSE)')
    ax.set_title(title)
    ax.legend()
    ax.set_yscale('log')  # Log scale helps see small improvements
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()
    return fig


# =============================================================================
# PLOT 2: PREDICTIONS VS ACTUAL
# Purpose: Shows how close predictions are to true values.
#          Points on diagonal = perfect predictions.
# =============================================================================
def plot_predictions(y_true: np.ndarray,
                     y_pred: np.ndarray,
                     target_names: List[str],
                     save_path: str = None):
    """
    Scatter plot of predicted vs actual values for each output.
    
    WHAT IT SHOWS:
    - X-axis: True/actual values
    - Y-axis: Model's predictions
    - Red dashed line: Perfect prediction (y=x)
    
    WHAT TO LOOK FOR:
    - Points close to red line = good predictions
    - Scattered points = poor predictions
    - R² value in title = coefficient of determination (1.0 = perfect)
    
    Args:
        y_true: Ground truth values (n_samples, n_outputs)
        y_pred: Predicted values (n_samples, n_outputs)
        target_names: Names for each output
        save_path: Where to save the figure
    """
    from sklearn.metrics import r2_score
    
    n_outputs = y_true.shape[1] if y_true.ndim > 1 else 1
    
    # Ensure we have correct number of names
    if len(target_names) != n_outputs:
        target_names = [f'Output {i+1}' for i in range(n_outputs)]
    
    fig, axes = plt.subplots(1, n_outputs, figsize=(5*n_outputs, 4))
    if n_outputs == 1:
        axes = [axes]
    
    for i, (ax, name) in enumerate(zip(axes, target_names)):
        y_t = y_true[:, i] if y_true.ndim > 1 else y_true
        y_p = y_pred[:, i] if y_pred.ndim > 1 else y_pred
        
        ax.scatter(y_t, y_p, alpha=0.5, s=20)
        
        # Perfect prediction line
        min_val = min(y_t.min(), y_p.min())
        max_val = max(y_t.max(), y_p.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        
        r2 = r2_score(y_t, y_p)
        ax.set_xlabel(f'Actual')
        ax.set_ylabel(f'Predicted')
        ax.set_title(f'{name}\nR² = {r2:.4f}')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()
    return fig


# =============================================================================
# PLOT 3: FEATURE IMPORTANCE (Permutation-based)
# Purpose: Shows which input features matter most for predictions.
#          Higher bar = more important feature.
# =============================================================================
def plot_feature_importance(importances: Dict[str, float],
                            title: str,
                            save_path: str = None):
    """
    Horizontal bar chart of feature importances.
    
    WHAT IT SHOWS:
    - Each bar = one input feature
    - Bar length = importance (how much prediction degrades when shuffled)
    
    WHAT TO LOOK FOR:
    - Long bars = critical features (model relies on them)
    - Short bars = less important features
    - All equal bars = model uses all features equally
    
    Args:
        importances: Dict mapping feature name to importance score
        title: Plot title
        save_path: Where to save the figure
    """
    # Sort by importance (descending)
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    names, values = zip(*sorted_items)
    
    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.4)))
    
    bars = ax.barh(range(len(names)), values, color='steelblue')
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel('Relative Importance')
    ax.set_title(title)
    ax.invert_yaxis()  # Highest at top
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{val:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()
    return fig


# =============================================================================
# PLOT 4: PARTIAL DEPENDENCE PLOTS (PDP)
# Purpose: Shows how each feature affects the output on average.
#          Reveals the marginal relationship between feature and prediction.
# =============================================================================
def plot_partial_dependence(model: nn.Module,
                            X: np.ndarray,
                            feature_names: List[str],
                            target_names: List[str],
                            device: str = 'cpu',
                            save_path: str = None):
    """
    Partial Dependence Plots for each feature-target combination.
    
    WHAT IT SHOWS:
    - X-axis: Feature value (from min to max in data)
    - Y-axis: Average model prediction when feature is fixed to that value
    
    WHAT TO LOOK FOR:
    - Upward slope = feature increases output
    - Downward slope = feature decreases output
    - Curved line = non-linear relationship
    - Flat line = feature has little effect on this output
    
    Args:
        model: Trained PyTorch model
        X: Input data (n_samples, n_features)
        feature_names: Names for each input feature
        target_names: Names for each output
        device: 'cpu' or 'cuda'
        save_path: Where to save the figure
    """
    model.eval()
    model = model.to(device)
    
    n_features = len(feature_names)
    n_outputs = len(target_names)
    
    fig, axes = plt.subplots(n_outputs, n_features, 
                             figsize=(3*n_features, 3*n_outputs))
    
    if n_outputs == 1:
        axes = axes.reshape(1, -1)
    if n_features == 1:
        axes = axes.reshape(-1, 1)
    
    for feat_idx, feat_name in enumerate(feature_names):
        # Create grid of feature values
        grid = np.linspace(X[:, feat_idx].min(), X[:, feat_idx].max(), 50)
        
        pdp_values = []
        for val in grid:
            X_modified = X.copy()
            X_modified[:, feat_idx] = val
            
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_modified).to(device)
                y_pred = model(X_tensor).cpu().numpy()
            
            pdp_values.append(y_pred.mean(axis=0))
        
        pdp_values = np.array(pdp_values)
        
        for out_idx in range(n_outputs):
            ax = axes[out_idx, feat_idx]
            ax.plot(grid, pdp_values[:, out_idx], 'b-', linewidth=2)
            ax.set_xlabel(feat_name, fontsize=9)
            
            if feat_idx == 0:
                ax.set_ylabel(target_names[out_idx], fontsize=9)
    
    plt.suptitle('Partial Dependence Plots', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()
    return fig


# =============================================================================
# PLOT 5: KAN UNIVARIATE FUNCTIONS
# Purpose: Shows the learned g_i(x_i) functions in KAN.
#          This is KAN's unique explainability advantage over MLP.
# =============================================================================
def plot_kan_functions(model,
                       feature_names: List[str],
                       target_names: List[str],
                       save_path: str = None):
    """
    Plot learned univariate functions g_i(x_i) from a KAN model.
    
    WHAT IT SHOWS:
    - Each subplot = one learned function g_i for input i → output j
    - X-axis: Input feature value
    - Y-axis: Contribution to output from this feature
    
    WHY THIS MATTERS:
    - KAN decomposes: output_j = sum_i g_{i,j}(x_i)
    - You can SEE exactly how each feature contributes
    - MLP cannot show this - it's a "black box"
    
    WHAT TO LOOK FOR:
    - Quadratic curve = feature² relationship
    - S-curve = sigmoid/tanh relationship
    - Linear = simple linear relationship
    - Flat = feature doesn't affect this output
    
    Args:
        model: Trained SimpleKAN model
        feature_names: Names for each input feature
        target_names: Names for each output
        save_path: Where to save the figure
    """
    n_inputs = model.input_dim
    n_outputs = model.output_dim
    
    # Ensure correct number of names
    if len(feature_names) != n_inputs:
        feature_names = [f'X{i+1}' for i in range(n_inputs)]
    if len(target_names) != n_outputs:
        target_names = [f'Y{i+1}' for i in range(n_outputs)]
    
    fig, axes = plt.subplots(n_outputs, n_inputs, 
                             figsize=(3*n_inputs, 3*n_outputs))
    
    if n_outputs == 1:
        axes = axes.reshape(1, -1)
    if n_inputs == 1:
        axes = axes.reshape(-1, 1)
    
    for out_idx in range(n_outputs):
        for in_idx in range(n_inputs):
            ax = axes[out_idx, in_idx]
            
            # Get learned function values
            func = model.get_univariate_function(in_idx, out_idx)
            x_vals, y_vals = func.get_function_values()
            
            ax.plot(x_vals, y_vals, 'b-', linewidth=2)
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            
            ax.set_xlabel(feature_names[in_idx], fontsize=9)
            if in_idx == 0:
                ax.set_ylabel(target_names[out_idx], fontsize=9)
    
    plt.suptitle('KAN Learned Univariate Functions g_i(x_i)', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()
    return fig


# =============================================================================
# PLOT 6: MODEL COMPARISON BAR CHART
# Purpose: Compare metrics (R², RMSE) across all models side by side.
# =============================================================================
def plot_model_comparison(results: Dict[str, Dict],
                          metric: str = 'R2',
                          save_path: str = None):
    """
    Bar chart comparing a metric across all models.
    
    WHAT IT SHOWS:
    - Each bar = one model
    - Bar height = metric value (R², RMSE, etc.)
    
    WHAT TO LOOK FOR:
    - Taller bar (for R²) = better model
    - Shorter bar (for RMSE) = better model
    - Compare same architecture with different optimizers
    
    Args:
        results: Dict mapping model name to metrics dict
        metric: Which metric to plot ('R2', 'RMSE', 'MAE')
        save_path: Where to save the figure
    """
    model_names = list(results.keys())
    values = [results[name]['metrics'].get(metric, 0) for name in model_names]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
    bars = ax.bar(range(len(model_names)), values, color=colors)
    
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.set_ylabel(metric)
    ax.set_title(f'Model Comparison: {metric}')
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()
    return fig


# =============================================================================
# UTILITY: Compute Permutation Feature Importance
# =============================================================================
def compute_feature_importance(model: nn.Module,
                               X: np.ndarray,
                               y: np.ndarray,
                               feature_names: List[str],
                               n_repeats: int = 10,
                               device: str = 'cpu') -> Dict[str, float]:
    """
    Compute permutation feature importance.
    
    HOW IT WORKS:
    1. Get baseline model performance (MSE)
    2. For each feature: shuffle its values, measure new MSE
    3. Importance = how much MSE increased (bigger = more important)
    4. Normalize so importances sum to 1.0
    
    Args:
        model: Trained model
        X: Input data
        y: Target data
        feature_names: Names for each feature
        n_repeats: How many times to shuffle (more = more stable)
        device: 'cpu' or 'cuda'
    
    Returns:
        Dict mapping feature name to importance score
    """
    model.eval()
    model = model.to(device)
    
    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.FloatTensor(y).to(device)
    
    # Baseline loss
    with torch.no_grad():
        y_pred = model(X_tensor)
        baseline_mse = nn.MSELoss()(y_pred, y_tensor).item()
    
    importances = {}
    
    for i, name in enumerate(feature_names):
        mse_increases = []
        
        for _ in range(n_repeats):
            X_shuffled = X.copy()
            np.random.shuffle(X_shuffled[:, i])
            
            with torch.no_grad():
                X_s_tensor = torch.FloatTensor(X_shuffled).to(device)
                y_pred_s = model(X_s_tensor)
                shuffled_mse = nn.MSELoss()(y_pred_s, y_tensor).item()
            
            mse_increases.append(shuffled_mse - baseline_mse)
        
        importances[name] = max(0, np.mean(mse_increases))
    
    # Normalize
    total = sum(importances.values())
    if total > 0:
        importances = {k: v/total for k, v in importances.items()}
    
    return importances


# =============================================================================
# MAIN: Generate All Visualizations for an Experiment
# =============================================================================
def generate_all_visualizations(models: Dict[str, nn.Module],
                                results: Dict[str, Dict],
                                data: Dict,
                                feature_names: List[str],
                                target_names: List[str],
                                save_dir: str,
                                device: str = 'cpu'):
    """
    Generate all standard visualizations for an experiment.
    
    This function creates:
    1. Training history for each model
    2. Predictions vs actual for each model
    3. Feature importance for each model
    4. Partial dependence plots for each model
    5. KAN univariate functions (for KAN models only)
    6. Model comparison charts
    
    Args:
        models: Dict mapping model name to trained model
        results: Dict mapping model name to results dict
        data: Data dict with X_test, y_test
        feature_names: Names for input features
        target_names: Names for outputs
        save_dir: Directory to save all figures
        device: 'cpu' or 'cuda'
    """
    from models import SimpleKAN
    
    os.makedirs(save_dir, exist_ok=True)
    
    X_test = data['X_test']
    y_test = data['y_test']
    
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    for name, model in models.items():
        safe_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        
        # 1. Training History
        if name in results and 'history' in results[name]:
            plot_training_history(
                results[name]['history'],
                title=f'{name} - Training History',
                save_path=os.path.join(save_dir, f'{safe_name}_training_history.png')
            )
        
        # 2. Predictions
        if 'y_true' in results.get(name, {}) and 'y_pred' in results.get(name, {}):
            plot_predictions(
                results[name]['y_true'],
                results[name]['y_pred'],
                target_names,
                save_path=os.path.join(save_dir, f'{safe_name}_predictions.png')
            )
        
        # 3. Feature Importance
        importances = compute_feature_importance(
            model, X_test, y_test, feature_names, device=device
        )
        plot_feature_importance(
            importances,
            title=f'{name} - Feature Importance',
            save_path=os.path.join(save_dir, f'{safe_name}_feature_importance.png')
        )
        
        # 4. Partial Dependence
        plot_partial_dependence(
            model, X_test, feature_names, target_names, device,
            save_path=os.path.join(save_dir, f'{safe_name}_pdp.png')
        )
        
        # 5. KAN Univariate Functions (only for KAN models)
        if isinstance(model, SimpleKAN):
            plot_kan_functions(
                model, feature_names, target_names,
                save_path=os.path.join(save_dir, f'{safe_name}_univariate_functions.png')
            )
    
    # 6. Model Comparison
    if len(results) > 1:
        plot_model_comparison(
            results, metric='R2',
            save_path=os.path.join(save_dir, 'model_comparison_r2.png')
        )
        plot_model_comparison(
            results, metric='RMSE',
            save_path=os.path.join(save_dir, 'model_comparison_rmse.png')
        )
    
    print(f"\nAll visualizations saved to: {save_dir}")
    print("="*60)


if __name__ == '__main__':
    """
    Run visualizations from command line.
    
    Usage:
        python visualization.py --save-dir results_energy --dataset energy
        python visualization.py --save-dir results_synt_add --dataset synt_add
    """
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description='Generate visualizations from saved experiment results')
    parser.add_argument('--save-dir', type=str, required=True,
                        help='Directory containing saved models (e.g., results_energy)')
    parser.add_argument('--dataset', type=str, default='auto',
                        choices=['energy', 'energy2', 'synt', 'synt_add', 'auto'],
                        help='Dataset type (auto-detects from save-dir name if not specified)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu or cuda)')
    
    args = parser.parse_args()
    
    # Auto-detect dataset from directory name
    if args.dataset == 'auto':
        if 'energy2' in args.save_dir:
            args.dataset = 'energy2'
        elif 'energy' in args.save_dir:
            args.dataset = 'energy'
        elif 'synt_add' in args.save_dir:
            args.dataset = 'synt_add'
        elif 'synt' in args.save_dir:
            args.dataset = 'synt'
        else:
            print("Could not auto-detect dataset. Please specify --dataset")
            exit(1)
    
    print(f"\n{'='*60}")
    print(f"VISUALIZATION GENERATOR")
    print(f"{'='*60}")
    print(f"Save directory: {args.save_dir}")
    print(f"Dataset: {args.dataset}")
    print(f"Device: {args.device}")
    
    # Import dependencies
    from models import MLP, ShallowMLP, SimpleKAN
    from data_loader import (
        load_data, preprocess_data,
        create_synthetic_datasets, get_synthetic_feature_names, get_synthetic_target_names,
        create_additive_synthetic_datasets, get_additive_synthetic_target_names
    )
    
    # Load data based on dataset type
    print(f"\nLoading {args.dataset} data...")
    
    if args.dataset == 'synt':
        data, _ = create_synthetic_datasets(num_samples=625, num_datasets=5)
        feature_names = get_synthetic_feature_names()
        target_names = get_synthetic_target_names(5)
        input_dim = 2
        output_dim = 5
    elif args.dataset == 'synt_add':
        data, _ = create_additive_synthetic_datasets(num_samples=625, num_datasets=5)
        feature_names = get_synthetic_feature_names()
        target_names = get_additive_synthetic_target_names(5)
        input_dim = 2
        output_dim = 5
    elif args.dataset == 'energy':
        X, y, _, _ = load_data()
        data = preprocess_data(X, y, num_outputs=5)
        feature_names = ['Relative Compactness', 'Surface Area', 'Wall Area', 'Roof Area',
                        'Overall Height', 'Orientation', 'Glazing Area', 'Glazing Area Distribution']
        target_names = ['Heating Load', 'Cooling Load', 'Total Load', 'Load Difference', 'Weighted Load']
        input_dim = 8
        output_dim = 5
    elif args.dataset == 'energy2':
        X, y, _, _ = load_data()
        data = preprocess_data(X, y, num_outputs=2)
        feature_names = ['Relative Compactness', 'Surface Area', 'Wall Area', 'Roof Area',
                        'Overall Height', 'Orientation', 'Glazing Area', 'Glazing Area Distribution']
        target_names = ['Heating Load', 'Cooling Load']
        input_dim = 8
        output_dim = 2
    
    X_test = data['X_test']
    y_test = data['y_test']
    
    # Find and load saved models
    model_files = {
        'mlp_model.pt': ('MLP (Adam)', MLP, {'input_dim': input_dim, 'output_dim': output_dim}),
        'shallow_mlp_model.pt': ('ShallowMLP (Adam)', ShallowMLP, {'input_dim': input_dim, 'output_dim': output_dim}),
        'shallow_mlp_lm_model.pt': ('ShallowMLP (Modified LM)', ShallowMLP, {'input_dim': input_dim, 'output_dim': output_dim}),
        'kan_adam_model.pt': ('SimpleKAN (Adam)', SimpleKAN, {'input_dim': input_dim, 'output_dim': output_dim}),
        'kan_lm_model.pt': ('SimpleKAN (Modified LM)', SimpleKAN, {'input_dim': input_dim, 'output_dim': output_dim}),
    }
    
    models = {}
    results = {}
    
    print(f"\nLoading models from {args.save_dir}...")
    
    for filename, (name, model_class, kwargs) in model_files.items():
        filepath = os.path.join(args.save_dir, filename)
        if os.path.exists(filepath):
            try:
                checkpoint = torch.load(filepath, map_location=args.device)
                
                # Detect dimensions from checkpoint
                state_dict = checkpoint.get('model_state_dict', checkpoint)
                
                # Create model with correct dimensions
                model = model_class(**kwargs)
                model.load_state_dict(state_dict)
                model.eval()
                models[name] = model
                
                # Get predictions for this model
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(X_test).to(args.device)
                    y_pred = model(X_tensor).cpu().numpy()
                
                # Compute metrics
                from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
                
                metrics = {
                    'R2': r2_score(y_test, y_pred),
                    'RMSE': float(np.sqrt(mean_squared_error(y_test, y_pred))),
                    'MAE': float(mean_absolute_error(y_test, y_pred))
                }
                
                results[name] = {
                    'metrics': metrics,
                    'y_true': y_test,
                    'y_pred': y_pred
                }
                
                print(f"  ✓ Loaded: {name} (R²={metrics['R2']:.4f})")
                
            except Exception as e:
                print(f"  ✗ Failed to load {filename}: {e}")
        else:
            print(f"  - Not found: {filename}")
    
    if not models:
        print("\nNo models found! Make sure you ran main.py first.")
        exit(1)
    
    print(f"\nLoaded {len(models)} models. Generating visualizations...")
    
    # Generate visualizations for each model
    for name, model in models.items():
        safe_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        
        # 1. Predictions
        if name in results:
            print(f"\n  Generating plots for {name}...")
            
            plot_predictions(
                results[name]['y_true'],
                results[name]['y_pred'],
                target_names,
                save_path=os.path.join(args.save_dir, f'{safe_name}_predictions_new.png')
            )
        
        # 2. Feature Importance
        importances = compute_feature_importance(
            model, X_test, y_test, feature_names, device=args.device
        )
        plot_feature_importance(
            importances,
            title=f'{name} - Feature Importance',
            save_path=os.path.join(args.save_dir, f'{safe_name}_feature_importance_new.png')
        )
        
        # 3. Partial Dependence
        plot_partial_dependence(
            model, X_test, feature_names, target_names, args.device,
            save_path=os.path.join(args.save_dir, f'{safe_name}_pdp_new.png')
        )
        
        # 4. KAN Functions (only for KAN models)
        if isinstance(model, SimpleKAN):
            plot_kan_functions(
                model, feature_names, target_names,
                save_path=os.path.join(args.save_dir, f'{safe_name}_kan_functions.png')
            )
    
    # 5. Model Comparison
    if len(results) > 1:
        plot_model_comparison(
            results, metric='R2',
            save_path=os.path.join(args.save_dir, 'model_comparison_r2_new.png')
        )
    
    print(f"\n{'='*60}")
    print(f"DONE! All visualizations saved to: {args.save_dir}")
    print(f"{'='*60}")

