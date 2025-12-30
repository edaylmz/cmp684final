"""
Main Entry Point for KAN Energy Forecasting with Modified LM Optimizer

This script runs the complete experiment:
1. Load and preprocess UCI Energy Efficiency dataset
2. Train MLP baseline with Adam optimizer
3. Train KAN model with Adam optimizer (for comparison)
4. Train KAN model with Modified Levenberg-Marquardt optimizer
5. Compare results and generate comprehensive explainability report
"""

import torch
import torch.nn as nn
import numpy as np
import argparse
import os
import json
from datetime import datetime

# Local imports
from data_loader import (
    load_data, 
    preprocess_data, 
    create_dataloaders, 
    create_multiple_datasets,
    create_five_datasets,
    create_synthetic_datasets,
    create_additive_synthetic_datasets,
    get_feature_names,
    get_target_names,
    get_synthetic_feature_names,
    get_synthetic_target_names,
    get_additive_synthetic_target_names
)
from models import MLP, ShallowMLP, KAN, SimpleKAN, count_parameters
from exact_modified_lm import ExactModifiedLM, train_exact_modified_lm
from train import train_standard, train_modified_lm, save_model
from evaluate import (
    evaluate_model,
    compute_metrics,
    plot_training_history,
    plot_predictions,
    generate_explainability_report,
    permutation_feature_importance,
    plot_feature_importance,
    plot_partial_dependence,
    plot_univariate_functions
)

# Set seeds for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='KAN Energy Forecasting with Modified LM')
    
    parser.add_argument('--epochs', type=int, default=300, help='Number of training epochs')
    parser.add_argument('--dataset', type=str, default='energy', 
                        choices=['energy', 'energy2', 'synt', 'synt_add'],
                        help='Dataset: energy (5 derived), energy2 (original 2), synt (mixed synthetic), synt_add (additive synthetic - KAN friendly)')
    parser.add_argument('--lr-mlp', type=float, default=1e-3, help='Learning rate for MLP')
    parser.add_argument('--lr-kan', type=float, default=5e-4, help='Learning rate for KAN')
    parser.add_argument('--hidden-dim', type=int, default=64, help='Hidden dimension for models')
    parser.add_argument('--num-basis', type=int, default=20, help='Number of basis functions for SimpleKAN')
    parser.add_argument('--num-basis-deep', type=int, default=50, help='Number of basis functions for DeepKAN')
    parser.add_argument('--kan-hidden-dim', type=int, default=32, help='Hidden dimension for DeepKAN')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--mask-threshold', type=float, default=0.3, help='Mask threshold for Modified LM')
    parser.add_argument('--mu', type=float, default=1.0, help='Initial damping factor for LM')
    parser.add_argument('--device', type=str, default='auto', help='Device (cpu/cuda/auto)')
    parser.add_argument('--save-dir', type=str, default='results', help='Directory to save results')
    parser.add_argument('--skip-mlp', action='store_true', help='Skip MLP training')
    parser.add_argument('--skip-kan-adam', action='store_true', help='Skip SimpleKAN+Adam training')
    parser.add_argument('--skip-kan-lm', action='store_true', help='Skip SimpleKAN+Modified LM training')
    
    return parser.parse_args()


def get_device(device_arg: str) -> str:
    """Get compute device."""
    if device_arg == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device_arg


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)


def print_metrics_table(metrics, model_name):
    """Print metrics in a formatted table."""
    print(f"\n{model_name} Test Metrics:")
    print("-"*40)
    print(f"  {'Metric':<25} {'Value':>10}")
    print("-"*40)
    for k, v in metrics.items():
        print(f"  {k:<25} {v:>10.4f}")
    print("-"*40)


def generate_comprehensive_explainability_report(models_dict, data, feature_names, target_names, save_dir, device):
    """
    Generate a comprehensive explainability report comparing all models.
    
    Args:
        models_dict: Dictionary of {model_name: model}
        data: Preprocessed data dictionary
        feature_names: List of feature names
        target_names: List of target names  
        save_dir: Directory to save results
        device: Compute device
    """
    print_section("COMPREHENSIVE EXPLAINABILITY ANALYSIS")
    
    X_test = data['X_test']
    y_test = data['y_test']
    
    # 1. Feature Importance Comparison
    print("\n1. PERMUTATION FEATURE IMPORTANCE")
    print("-"*50)
    
    all_importances = {}
    for name, model in models_dict.items():
        print(f"\nComputing for {name}...")
        importances = permutation_feature_importance(
            model, X_test, y_test, feature_names, n_repeats=10, device=device
        )
        all_importances[name] = importances
        
        # Print ranking
        print(f"\n{name} - Feature Importance Ranking:")
        for rank, (feat, imp) in enumerate(sorted(importances.items(), key=lambda x: x[1], reverse=True), 1):
            print(f"  {rank}. {feat}: {imp:.4f}")
        
        # Save individual plot
        plot_feature_importance(
            importances, 
            title=f'{name} - Feature Importance',
            save_path=os.path.join(save_dir, f'{name.lower().replace(" ", "_")}_feature_importance.png')
        )
    
    # 2. Compare Feature Importances Across Models
    print("\n2. FEATURE IMPORTANCE COMPARISON ACROSS MODELS")
    print("-"*50)
    
    comparison_data = []
    for feat in feature_names:
        row = {'Feature': feat}
        for name, imps in all_importances.items():
            row[name] = imps.get(feat, 0)
        comparison_data.append(row)
    
    print(f"\n{'Feature':<30}", end='')
    for name in models_dict.keys():
        print(f"{name:>15}", end='')
    print()
    print("-"*75)
    
    for row in comparison_data:
        print(f"{row['Feature']:<30}", end='')
        for name in models_dict.keys():
            print(f"{row[name]:>15.4f}", end='')
        print()
    
    # 3. KAN-specific Explainability (Univariate Functions)
    print("\n3. KAN UNIVARIATE FUNCTION ANALYSIS")
    print("-"*50)
    
    for name, model in models_dict.items():
        if isinstance(model, SimpleKAN):
            print(f"\nAnalyzing learned functions for {name}...")
            print("These functions g_i(x_i) show how each feature contributes to the prediction.")
            
            # Plot univariate functions
            plot_univariate_functions(
                model, feature_names, target_names,
                save_path=os.path.join(save_dir, f'{name.lower().replace(" ", "_")}_univariate_functions.png')
            )
            
            # Analyze function characteristics
            print(f"\n{name} - Learned Function Characteristics:")
            for out_idx, out_name in enumerate(target_names):
                print(f"\n  Target: {out_name}")
                for in_idx, feat_name in enumerate(feature_names):
                    func = model.get_univariate_function(in_idx, out_idx)
                    x_vals, y_vals = func.get_function_values()
                    
                    # Compute statistics
                    y_range = y_vals.max() - y_vals.min()
                    y_mean = y_vals.mean()
                    
                    # Determine relationship type
                    if y_range < 0.01:
                        rel_type = "Constant (no effect)"
                    elif np.corrcoef(x_vals, y_vals)[0,1] > 0.8:
                        rel_type = "Positive linear"
                    elif np.corrcoef(x_vals, y_vals)[0,1] < -0.8:
                        rel_type = "Negative linear"
                    else:
                        rel_type = "Non-linear"
                    
                    print(f"    {feat_name:<30}: Range={y_range:.4f}, Type={rel_type}")
    
    # 4. Partial Dependence Plots for all models
    print("\n4. PARTIAL DEPENDENCE ANALYSIS")
    print("-"*50)
    
    for name, model in models_dict.items():
        print(f"\nGenerating PDP for {name}...")
        plot_partial_dependence(
            model, X_test, feature_names, target_names, device,
            save_path=os.path.join(save_dir, f'{name.lower().replace(" ", "_")}_pdp.png')
        )
    
    # 5. Summary Report
    print("\n5. EXPLAINABILITY SUMMARY")
    print("-"*50)
    
    # Find most important features across all models
    avg_importance = {}
    for feat in feature_names:
        avg_importance[feat] = np.mean([imps.get(feat, 0) for imps in all_importances.values()])
    
    sorted_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)
    
    print("\nMost Important Features (averaged across all models):")
    for rank, (feat, imp) in enumerate(sorted_features, 1):
        print(f"  {rank}. {feat}: {imp:.4f}")
    
    print("\nKey Insights:")
    print(f"  - Most influential feature: {sorted_features[0][0]}")
    print(f"  - Least influential feature: {sorted_features[-1][0]}")
    
    # Save summary to file
    summary_path = os.path.join(save_dir, 'explainability_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("EXPLAINABILITY SUMMARY REPORT\n")
        f.write("="*50 + "\n\n")
        f.write("Feature Importance Ranking (averaged across models):\n")
        for rank, (feat, imp) in enumerate(sorted_features, 1):
            f.write(f"  {rank}. {feat}: {imp:.4f}\n")
        f.write("\n\nPer-Model Feature Importances:\n")
        for name, imps in all_importances.items():
            f.write(f"\n{name}:\n")
            for feat, imp in sorted(imps.items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {feat}: {imp:.4f}\n")
    
    print(f"\nExplainability summary saved to: {summary_path}")
    
    return all_importances


def run_experiment(args):
    """Run the complete experiment."""
    
    # Setup
    device = get_device(args.device)
    print(f"Using device: {device}")
    print(f"Random seed: {SEED}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Store results
    results = {
        'timestamp': datetime.now().isoformat(),
        'args': vars(args),
        'device': device,
        'seed': SEED
    }
    
    models = {}  # Store trained models for comparison
    
    # =========================================================================
    # 1. Load and Preprocess Data
    # =========================================================================
    print_section("STEP 1: Loading and Preprocessing Data")
    
    if args.dataset == 'synt':
        # Synthetic orthogonal datasets (like the paper)
        print("Using SYNTHETIC dataset with orthogonal target functions")
        num_datasets = 5
        input_dim = 2
        data, datasets_lm = create_synthetic_datasets(
            num_samples=625, num_datasets=num_datasets, seed=SEED
        )
        loaders = create_dataloaders(data, batch_size=args.batch_size)
        feature_names = get_synthetic_feature_names()
        target_names = get_synthetic_target_names(num_datasets)
        num_features = input_dim
        num_targets = num_datasets
    elif args.dataset == 'synt_add':
        # ADDITIVE synthetic datasets (KAN-friendly - all targets are f(x,y) = g(x) + h(y))
        print("Using ADDITIVE SYNTHETIC dataset (KAN-friendly)")
        num_datasets = 5
        input_dim = 2
        data, datasets_lm = create_additive_synthetic_datasets(
            num_samples=625, num_datasets=num_datasets, seed=SEED
        )
        loaders = create_dataloaders(data, batch_size=args.batch_size)
        feature_names = get_synthetic_feature_names()
        target_names = get_additive_synthetic_target_names(num_datasets)
        num_features = input_dim
        num_targets = num_datasets
    elif args.dataset == 'energy2':
        # Original UCI Energy dataset with 2 targets (no derived datasets)
        print("Using UCI Energy Efficiency dataset (ORIGINAL 2 TARGETS)")
        X, y, feature_cols, target_cols = load_data()
        data = preprocess_data(X, y, seed=SEED)
        loaders = create_dataloaders(data, batch_size=args.batch_size)
        feature_names = get_feature_names()
        target_names = get_target_names()  # Just Heating and Cooling
        num_features = len(feature_cols)
        num_targets = len(target_cols)  # = 2
        datasets_lm = None  # No multi-dataset for Modified LM (will skip LM experiments)
        print(f"\n  Original targets: {target_names}")
        print("  NOTE: Modified LM experiments will be skipped (requires 5+ datasets)")
    else:
        # UCI Energy Efficiency dataset with 5 derived targets
        print("Using UCI Energy Efficiency dataset (5 DERIVED TARGETS)")
        X, y, feature_cols, target_cols = load_data()
        
        # Create 5 derived targets from original 2 (Heating, Cooling)
        import numpy as np
        y1 = y[:, 0:1]  # Heating Load
        y2 = y[:, 1:2]  # Cooling Load
        y3 = (y1 + y2) / 2  # Total Load (average)
        y4 = y1 - y2  # Load Difference
        y5 = 0.7 * y1 + 0.3 * y2  # Weighted Load
        y_derived = np.hstack([y1, y2, y3, y4, y5])
        
        data = preprocess_data(X, y_derived, seed=SEED)
        loaders = create_dataloaders(data, batch_size=args.batch_size)
        feature_names = get_feature_names()
        # Use 5-target names for derived datasets
        target_names = ['Heating Load', 'Cooling Load', 'Total Load', 'Load Difference', 'Weighted Load']
        num_features = len(feature_cols)
        num_targets = 5  # 5 derived targets
        datasets_lm = None  # Will be created later for LM training
    
    print(f"\nDataset type: {args.dataset}")
    print(f"Train/Val/Test split: {len(data['X_train'])}/{len(data['X_val'])}/{len(data['X_test'])}")
    print(f"\nFeatures ({num_features}):")
    for i, name in enumerate(feature_names):
        print(f"  X{i+1}: {name}")
    print(f"\nTargets ({num_targets}):")
    for i, name in enumerate(target_names):
        print(f"  Y{i+1}: {name}")
    
    results['data'] = {
        'dataset_type': args.dataset,
        'train_samples': len(data['X_train']),
        'val_samples': len(data['X_val']),
        'test_samples': len(data['X_test']),
        'num_features': num_features,
        'num_targets': num_targets
    }
    
    # =========================================================================
    # 2. Train MLP Baseline (Adam)
    # =========================================================================
    if not args.skip_mlp:
        print_section("STEP 2: Training MLP Baseline (Adam Optimizer)")
        
        mlp = MLP(input_dim=num_features, hidden_dim=args.hidden_dim, output_dim=num_targets)
        print(f"Model: MLP")
        print(f"Architecture: {num_features} -> {args.hidden_dim} -> {args.hidden_dim} -> {num_targets}")
        print(f"Parameters: {count_parameters(mlp)}")
        print(f"Optimizer: AdamW (lr={args.lr_mlp})")        
        history_mlp = train_standard(
            mlp, loaders['train'], loaders['val'],
            num_epochs=args.epochs, lr=args.lr_mlp, device=device
        )
        
        metrics_mlp, y_true_mlp, y_pred_mlp = evaluate_model(
            mlp, loaders['test'], device, data['scaler_y']
        )
        
        print_metrics_table(metrics_mlp, "MLP")
        
        save_model(mlp, os.path.join(args.save_dir, 'mlp_model.pt'), history_mlp)
        plot_training_history(history_mlp, 'MLP Training History (Adam)',
                             os.path.join(args.save_dir, 'mlp_training_history.png'))
        plot_predictions(y_true_mlp, y_pred_mlp, target_names,
                        os.path.join(args.save_dir, 'mlp_predictions.png'))
        
        models['MLP (Adam)'] = mlp
        results['mlp'] = {
            'parameters': count_parameters(mlp),
            'training_time': history_mlp['training_time'],
            'best_val_loss': history_mlp['best_val_loss'],
            'metrics': metrics_mlp
        }
    
    # =========================================================================
    # 3. Train ShallowMLP (same params as SimpleKAN for fair comparison)
    # =========================================================================
    print_section("STEP 3: Training ShallowMLP (Adam Optimizer)")
    
    # First, create SimpleKAN to get its parameter count
    temp_kan = SimpleKAN(input_dim=num_features, output_dim=num_targets, num_basis=args.num_basis)
    kan_params = count_parameters(temp_kan)
    del temp_kan
    
    # Calculate hidden dim to match SimpleKAN params
    # ShallowMLP params: input*h + h + h*output + output = (input + 1 + output) * h + output
    # Solve for h: h = (kan_params - output) / (input + 1 + output)
    shallow_hidden = max(1, (kan_params - num_targets) // (num_features + 1 + num_targets))
    
    shallow_mlp = ShallowMLP(input_dim=num_features, hidden_dim=shallow_hidden, output_dim=num_targets)
    actual_params = count_parameters(shallow_mlp)
    print(f"Model: ShallowMLP (Single hidden layer)")
    print(f"Architecture: {num_features} -> {shallow_hidden} -> {num_targets}")
    print(f"Parameters: {actual_params} (SimpleKAN has {kan_params})")
    print(f"Optimizer: AdamW (lr={args.lr_mlp})")
    
    history_shallow = train_standard(
        shallow_mlp, loaders['train'], loaders['val'],
        num_epochs=args.epochs, lr=args.lr_mlp, device=device
    )
    
    metrics_shallow, y_true_shallow, y_pred_shallow = evaluate_model(
        shallow_mlp, loaders['test'], device, data['scaler_y']
    )
    
    print_metrics_table(metrics_shallow, "ShallowMLP")
    
    save_model(shallow_mlp, os.path.join(args.save_dir, 'shallow_mlp_model.pt'), history_shallow)
    plot_training_history(history_shallow, 'ShallowMLP Training History (Adam)',
                         os.path.join(args.save_dir, 'shallow_mlp_training_history.png'))
    plot_predictions(y_true_shallow, y_pred_shallow, target_names,
                    os.path.join(args.save_dir, 'shallow_mlp_predictions.png'))
    
    models['ShallowMLP (Adam)'] = shallow_mlp
    results['shallow_mlp'] = {
        'parameters': count_parameters(shallow_mlp),
        'training_time': history_shallow['training_time'],
        'best_val_loss': history_shallow['best_val_loss'],
        'metrics': metrics_shallow
    }
    
    # =========================================================================
    # 4. Train ShallowMLP with Modified LM Optimizer (same params as SimpleKAN)
    # =========================================================================
    print_section("STEP 4: Training ShallowMLP (Modified Levenberg-Marquardt Optimizer)")
    
    # Handle different dataset types
    if args.dataset in ['synt', 'synt_add']:
        # Use pre-created datasets from synthetic generation
        datasets_mlp = datasets_lm
        num_outputs_mlp = len(datasets_mlp)
    elif args.dataset == 'energy2':
        # For original 2-target energy dataset, create 2 datasets (one per target)
        datasets_mlp = [
            {
                'X_train': data['X_train'], 'X_val': data['X_val'], 'X_test': data['X_test'],
                'y_train': data['y_train'][:, 0:1], 'y_val': data['y_val'][:, 0:1], 'y_test': data['y_test'][:, 0:1],
                'name': 'Heating Load', 'output_idx': 0
            },
            {
                'X_train': data['X_train'], 'X_val': data['X_val'], 'X_test': data['X_test'],
                'y_train': data['y_train'][:, 1:2], 'y_val': data['y_val'][:, 1:2], 'y_test': data['y_test'][:, 1:2],
                'name': 'Cooling Load', 'output_idx': 1
            }
        ]
        num_outputs_mlp = 2
    else:
        # energy dataset with 5 derived targets
        datasets_mlp = create_five_datasets(data)
        num_outputs_mlp = 5
    
    # Create ShallowMLP with correct output dimension
    shallow_mlp_lm = ShallowMLP(input_dim=num_features, hidden_dim=shallow_hidden, output_dim=num_outputs_mlp)
    print(f"Model: ShallowMLP (Single hidden layer)")
    print(f"Architecture: {num_features} -> {shallow_hidden} -> {num_outputs_mlp}")
    print(f"Parameters: {count_parameters(shallow_mlp_lm)} (same as SimpleKAN)")
    print(f"Optimizer: EXACT Modified LM (μ_init=0.01)")
    
    train_datasets_mlp = [
        {'X': torch.FloatTensor(ds['X_train']), 'y': torch.FloatTensor(ds['y_train'])} 
        for ds in datasets_mlp
    ]
    val_datasets_mlp = [
        {'X': torch.FloatTensor(ds['X_val']), 'y': torch.FloatTensor(ds['y_val'])} 
        for ds in datasets_mlp
    ]
    
    # Generate masks using EXACT paper method
    num_params_mlp = count_parameters(shallow_mlp_lm)
    masks_mlp = ExactModifiedLM.generate_masks(
        num_params=num_params_mlp,
        num_datasets=len(datasets_mlp), 
        threshold=args.mask_threshold,
        seed=SEED
    )
    
    output_indices_mlp = [ds['output_idx'] for ds in datasets_mlp]
    
    print(f"\nMulti-Dataset Learning Setup ({len(datasets_mlp)} datasets):")
    for i, (ds, mask) in enumerate(zip(datasets_mlp, masks_mlp)):
        active_params = mask.sum().item()
        total_params = len(mask)
        print(f"  Dataset {i+1} ({ds['name']}): {active_params:.0f}/{total_params} params ({100*active_params/total_params:.1f}%) -> Output {output_indices_mlp[i]}")
    
    # Use higher mu_init for larger networks to ensure stability
    mu_init_lm = 1.0 if args.dataset in ['energy', 'energy2'] else 0.01
    
    # Train with Modified LM
    history_shallow_lm = train_exact_modified_lm(
        shallow_mlp_lm, train_datasets_mlp, val_datasets_mlp, masks_mlp,
        output_indices=output_indices_mlp,
        num_epochs=args.epochs, mu_init=mu_init_lm, device=device
    )
    
    metrics_shallow_lm, y_true_shallow_lm, y_pred_shallow_lm = evaluate_model(
        shallow_mlp_lm, loaders['test'], device, data['scaler_y']
    )
    
    print_metrics_table(metrics_shallow_lm, "ShallowMLP (Modified LM)")
    
    save_model(shallow_mlp_lm, os.path.join(args.save_dir, 'shallow_mlp_lm_model.pt'), history_shallow_lm)
    plot_training_history(history_shallow_lm, 'ShallowMLP Training History (Modified LM)',
                         os.path.join(args.save_dir, 'shallow_mlp_lm_training_history.png'))
    plot_predictions(y_true_shallow_lm, y_pred_shallow_lm, target_names,
                    os.path.join(args.save_dir, 'shallow_mlp_lm_predictions.png'))
    
    models['ShallowMLP (Modified LM)'] = shallow_mlp_lm
    results['shallow_mlp_lm'] = {
        'parameters': count_parameters(shallow_mlp_lm),
        'training_time': history_shallow_lm['training_time'],
        'best_val_loss': history_shallow_lm['best_val_loss'],
        'metrics': metrics_shallow_lm,
        'mask_threshold': args.mask_threshold
    }
    
    # =========================================================================
    # 5. Train SimpleKAN with Adam Optimizer (single-layer for interpretability)
    # =========================================================================
    if not args.skip_kan_adam:
        print_section("STEP 5: Training SimpleKAN (Adam Optimizer)")
        
        kan_adam = SimpleKAN(input_dim=num_features, output_dim=num_targets, num_basis=args.num_basis)
        print(f"Model: SimpleKAN (Single-layer Kolmogorov-Arnold Network)")
        print(f"Architecture: {num_features} inputs -> {args.num_basis} basis functions -> {num_targets} outputs")
        print(f"Parameters: {count_parameters(kan_adam)}")
        print(f"Optimizer: AdamW (lr={args.lr_kan})")
        
        history_kan_adam = train_standard(
            kan_adam, loaders['train'], loaders['val'],
            num_epochs=args.epochs, lr=args.lr_kan, device=device
        )
        
        metrics_kan_adam, y_true_kan_adam, y_pred_kan_adam = evaluate_model(
            kan_adam, loaders['test'], device, data['scaler_y']
        )
        
        print_metrics_table(metrics_kan_adam, "KAN (Adam)")
        
        save_model(kan_adam, os.path.join(args.save_dir, 'kan_adam_model.pt'), history_kan_adam)
        plot_training_history(history_kan_adam, 'KAN Training History (Adam)',
                             os.path.join(args.save_dir, 'kan_adam_training_history.png'))
        plot_predictions(y_true_kan_adam, y_pred_kan_adam, target_names,
                        os.path.join(args.save_dir, 'kan_adam_predictions.png'))
        
        models['SimpleKAN (Adam)'] = kan_adam
        results['kan_adam'] = {
            'parameters': count_parameters(kan_adam),
            'training_time': history_kan_adam['training_time'],
            'best_val_loss': history_kan_adam['best_val_loss'],
            'metrics': metrics_kan_adam
        }
    
    # =========================================================================
    # 6. Train SimpleKAN with Modified LM Optimizer (multi-dataset learning)
    # =========================================================================
    if not args.skip_kan_lm:
        print_section("STEP 6: Training SimpleKAN (Modified Levenberg-Marquardt Optimizer)")
        
        # Handle different dataset types
        if args.dataset in ['synt', 'synt_add']:
            # Use pre-created datasets from synthetic generation
            datasets = datasets_lm
            num_outputs_lm = len(datasets)
        elif args.dataset == 'energy2':
            # For original 2-target energy dataset, create 2 datasets
            datasets = [
                {
                    'X_train': data['X_train'], 'X_val': data['X_val'], 'X_test': data['X_test'],
                    'y_train': data['y_train'][:, 0:1], 'y_val': data['y_val'][:, 0:1], 'y_test': data['y_test'][:, 0:1],
                    'name': 'Heating Load', 'output_idx': 0
                },
                {
                    'X_train': data['X_train'], 'X_val': data['X_val'], 'X_test': data['X_test'],
                    'y_train': data['y_train'][:, 1:2], 'y_val': data['y_val'][:, 1:2], 'y_test': data['y_test'][:, 1:2],
                    'name': 'Cooling Load', 'output_idx': 1
                }
            ]
            num_outputs_lm = 2
        else:
            # Create 5 datasets from energy data
            datasets = create_five_datasets(data)
            num_outputs_lm = 5
        
        kan_lm = SimpleKAN(input_dim=num_features, output_dim=num_outputs_lm, num_basis=args.num_basis)
        print(f"Model: KAN (Kolmogorov-Arnold Network)")
        print(f"Architecture: {num_features} inputs -> {args.num_basis} basis functions -> {num_outputs_lm} outputs")
        print(f"Parameters: {count_parameters(kan_lm)}")
        print(f"Optimizer: EXACT Modified LM (from paper)")
        
        train_datasets = [
            {'X': torch.FloatTensor(ds['X_train']), 'y': torch.FloatTensor(ds['y_train'])} 
            for ds in datasets
        ]
        val_datasets = [
            {'X': torch.FloatTensor(ds['X_val']), 'y': torch.FloatTensor(ds['y_val'])} 
            for ds in datasets
        ]
        
        # Generate masks using EXACT paper method
        num_params_kan = count_parameters(kan_lm)
        masks = ExactModifiedLM.generate_masks(
            num_params=num_params_kan,
            num_datasets=len(datasets), 
            threshold=args.mask_threshold,
            seed=SEED
        )
        
        # Output indices from the dataset definitions
        output_indices = [ds['output_idx'] for ds in datasets]
        
        # Use higher mu_init for larger networks to ensure stability
        mu_init_kan = 1.0 if args.dataset in ['energy', 'energy2'] else 0.01
        
        print(f"\nMulti-Dataset Learning Setup ({len(datasets)} datasets):")
        for i, (ds, mask) in enumerate(zip(datasets, masks)):
            active_params = mask.sum().item()
            total_params = len(mask)
            print(f"  Dataset {i+1} ({ds['name']}): {active_params:.0f}/{total_params} params ({100*active_params/total_params:.1f}%) -> Output {output_indices[i]}")
        
        # Train with Modified LM
        history_kan_lm = train_exact_modified_lm(
            kan_lm, train_datasets, val_datasets, masks,
            output_indices=output_indices,
            num_epochs=args.epochs, mu_init=mu_init_kan, device=device
        )
        
        metrics_kan_lm, y_true_kan_lm, y_pred_kan_lm = evaluate_model(
            kan_lm, loaders['test'], device, data['scaler_y']
        )
        
        print_metrics_table(metrics_kan_lm, "KAN (Modified LM)")
        
        save_model(kan_lm, os.path.join(args.save_dir, 'kan_lm_model.pt'), history_kan_lm)
        plot_training_history(history_kan_lm, 'KAN Training History (Modified LM)',
                             os.path.join(args.save_dir, 'kan_lm_training_history.png'))
        plot_predictions(y_true_kan_lm, y_pred_kan_lm, target_names,
                        os.path.join(args.save_dir, 'kan_lm_predictions.png'))
        
        models['SimpleKAN (Modified LM)'] = kan_lm
        results['kan_lm'] = {
            'parameters': count_parameters(kan_lm),
            'training_time': history_kan_lm['training_time'],
            'best_val_loss': history_kan_lm['best_val_loss'],
            'metrics': metrics_kan_lm,
            'mask_threshold': args.mask_threshold
        }
    
    # =========================================================================
    # 7. Comprehensive Explainability Analysis
    # =========================================================================
    if len(models) > 0:
        all_importances = generate_comprehensive_explainability_report(
            models, data, feature_names, target_names, args.save_dir, device
        )
        results['feature_importances'] = {
            name: {k: float(v) for k, v in imps.items()} 
            for name, imps in all_importances.items()
        }
    
    # =========================================================================
    # 8. Final Comparison Summary
    # =========================================================================
    print_section("FINAL COMPARISON SUMMARY")
    
    if len(results) > 3:  # More than just timestamp, args, device
        # Print comparison table
        model_keys = [k for k in ['mlp', 'shallow_mlp', 'shallow_mlp_lm', 'kan_adam', 'kan_lm'] if k in results]
        model_names = {
            'mlp': 'MLP', 
            'shallow_mlp': 'ShallowMLP',
            'shallow_mlp_lm': 'ShallowMLP-LM',
            'kan_adam': 'SimpleKAN', 
            'kan_lm': 'SimpleKAN-LM'
        }
        
        if len(model_keys) > 1:
            print(f"\n{'Metric':<15}", end='')
            for key in model_keys:
                print(f"{model_names[key]:>18}", end='')
            print()
            print("-"*(15 + 18*len(model_keys)))
            
            for metric in ['RMSE', 'MAE', 'R2', 'RMSE_Y1', 'RMSE_Y2']:
                if metric in results[model_keys[0]]['metrics']:
                    print(f"{metric:<15}", end='')
                    for key in model_keys:
                        val = results[key]['metrics'].get(metric, 0)
                        print(f"{val:>18.4f}", end='')
                    print()
            
            print("-"*(15 + 18*len(model_keys)))
            print(f"{'Parameters':<15}", end='')
            for key in model_keys:
                print(f"{results[key]['parameters']:>18}", end='')
            print()
            print(f"{'Train Time (s)':<15}", end='')
            for key in model_keys:
                print(f"{results[key]['training_time']:>18.2f}", end='')
            print()
            
            # Determine best model
            print("\n" + "-"*60)
            best_r2_key = max(model_keys, key=lambda k: results[k]['metrics'].get('R2', 0))
            best_rmse_key = min(model_keys, key=lambda k: results[k]['metrics'].get('RMSE', float('inf')))
            
            print(f"Best R² Score: {model_names[best_r2_key]} ({results[best_r2_key]['metrics']['R2']:.4f})")
            print(f"Best RMSE: {model_names[best_rmse_key]} ({results[best_rmse_key]['metrics']['RMSE']:.4f})")
    
    # Save results
    results_path = os.path.join(args.save_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nAll results saved to: {results_path}")
    
    print_section("EXPERIMENT COMPLETE")
    print(f"\nOutput directory: {os.path.abspath(args.save_dir)}")
    print("Generated files:")
    for f in os.listdir(args.save_dir):
        print(f"  - {f}")
    
    return results


if __name__ == '__main__':
    args = parse_args()
    run_experiment(args)
