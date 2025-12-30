"""
Data Loader for UCI Energy Efficiency Dataset

This module handles data loading, preprocessing, and multi-dataset generation
for the KAN-based building energy forecasting project.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import urllib.request
import os

# Set random seed for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class EnergyEfficiencyDataset(Dataset):
    """PyTorch Dataset for Energy Efficiency data."""
    
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def download_dataset(data_dir='data'):
    """Download UCI Energy Efficiency dataset."""
    os.makedirs(data_dir, exist_ok=True)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
    filepath = os.path.join(data_dir, 'ENB2012_data.xlsx')
    
    if not os.path.exists(filepath):
        print("Downloading UCI Energy Efficiency dataset...")
        urllib.request.urlretrieve(url, filepath)
        print(f"Dataset saved to {filepath}")
    
    return filepath


def load_data(filepath=None):
    """
    Load and preprocess the Energy Efficiency dataset.
    
    Features (X1-X8):
        X1: Relative Compactness
        X2: Surface Area
        X3: Wall Area
        X4: Roof Area
        X5: Overall Height
        X6: Orientation
        X7: Glazing Area
        X8: Glazing Area Distribution
    
    Targets:
        Y1: Heating Load
        Y2: Cooling Load
    """
    if filepath is None:
        filepath = download_dataset()
    
    # Load Excel file
    df = pd.read_excel(filepath)
    
    # Remove any unnamed columns (sometimes Excel files have extra columns)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    # Features and targets
    feature_cols = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']
    target_cols = ['Y1', 'Y2']
    
    X = df[feature_cols].values
    y = df[target_cols].values
    
    return X, y, feature_cols, target_cols


def preprocess_data(X, y, test_size=0.15, val_size=0.15, seed=SEED):
    """
    Preprocess data: z-score normalization and train/val/test split.
    
    Args:
        X: Feature matrix
        y: Target matrix
        test_size: Proportion for test set (default: 0.15)
        val_size: Proportion for validation set (default: 0.15)
        seed: Random seed
    
    Returns:
        Dictionary containing preprocessed data and scalers
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    
    # Second split: separate validation set from training
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=seed
    )
    
    # Z-score normalization (fit on training data only)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)
    
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)
    y_test_scaled = scaler_y.transform(y_test)
    
    return {
        'X_train': X_train_scaled,
        'X_val': X_val_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train_scaled,
        'y_val': y_val_scaled,
        'y_test': y_test_scaled,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'X_train_raw': X_train,
        'X_val_raw': X_val,
        'X_test_raw': X_test,
        'y_train_raw': y_train,
        'y_val_raw': y_val,
        'y_test_raw': y_test
    }


def create_multiple_datasets(data_dict, num_datasets=2, seed=SEED):
    """
    Create multiple dataset variants for multi-dataset learning.
    
    This function creates separate datasets for:
    - Dataset 1: Heating Load prediction (Y1)
    - Dataset 2: Cooling Load prediction (Y2)
    
    This allows the Modified LM algorithm to learn both tasks
    simultaneously with different mask vectors.
    
    Args:
        data_dict: Dictionary from preprocess_data()
        num_datasets: Number of datasets (default 2)
        seed: Random seed
    
    Returns:
        List of dataset dictionaries, one per task
    """
    datasets = []
    
    # Dataset 1: Heating Load (Y1)
    datasets.append({
        'name': 'Heating Load',
        'X_train': data_dict['X_train'],
        'X_val': data_dict['X_val'],
        'X_test': data_dict['X_test'],
        'y_train': data_dict['y_train'][:, 0:1],
        'y_val': data_dict['y_val'][:, 0:1],
        'y_test': data_dict['y_test'][:, 0:1]
    })
    
    # Dataset 2: Cooling Load (Y2)
    datasets.append({
        'name': 'Cooling Load',
        'X_train': data_dict['X_train'],
        'X_val': data_dict['X_val'],
        'X_test': data_dict['X_test'],
        'y_train': data_dict['y_train'][:, 1:2],
        'y_val': data_dict['y_val'][:, 1:2],
        'y_test': data_dict['y_test'][:, 1:2]
    })
    
    return datasets[:num_datasets]


def create_five_datasets(data_dict, seed=SEED):
    """
    Create 5 dataset variants similar to the paper's approach.
    
    The paper uses 4 orthogonal functions over the same input domain.
    Here we create 5 different target transformations from the energy data:
    
    1. Heating Load (Y1) - original
    2. Cooling Load (Y2) - original  
    3. Total Load (Y1 + Y2)
    4. Load Difference (Y1 - Y2)
    5. Weighted Average (0.6*Y1 + 0.4*Y2)
    
    Each dataset represents a different "task" that shares the same
    input features but has different target relationships.
    
    Args:
        data_dict: Dictionary from preprocess_data()
        seed: Random seed
    
    Returns:
        List of 5 dataset dictionaries with output_index for the model
    """
    np.random.seed(seed)
    
    # Get original data
    y_train = data_dict['y_train']  # (N, 2) - [Heating, Cooling]
    y_val = data_dict['y_val']
    y_test = data_dict['y_test']
    
    datasets = []
    
    # Dataset 1: Heating Load (output index 0)
    datasets.append({
        'name': 'Heating Load',
        'output_idx': 0,
        'X_train': data_dict['X_train'],
        'X_val': data_dict['X_val'],
        'X_test': data_dict['X_test'],
        'y_train': y_train[:, 0:1],
        'y_val': y_val[:, 0:1],
        'y_test': y_test[:, 0:1]
    })
    
    # Dataset 2: Cooling Load (output index 1)
    datasets.append({
        'name': 'Cooling Load',
        'output_idx': 1,
        'X_train': data_dict['X_train'],
        'X_val': data_dict['X_val'],
        'X_test': data_dict['X_test'],
        'y_train': y_train[:, 1:2],
        'y_val': y_val[:, 1:2],
        'y_test': y_test[:, 1:2]
    })
    
    # Dataset 3: Total Load (output index 2)
    # Y3 = Y1 + Y2 (normalized)
    y3_train = (y_train[:, 0:1] + y_train[:, 1:2]) / 2
    y3_val = (y_val[:, 0:1] + y_val[:, 1:2]) / 2
    y3_test = (y_test[:, 0:1] + y_test[:, 1:2]) / 2
    datasets.append({
        'name': 'Total Load',
        'output_idx': 2,
        'X_train': data_dict['X_train'],
        'X_val': data_dict['X_val'],
        'X_test': data_dict['X_test'],
        'y_train': y3_train,
        'y_val': y3_val,
        'y_test': y3_test
    })
    
    # Dataset 4: Load Difference (output index 3)
    # Y4 = Y1 - Y2 (captures the gap between heating and cooling)
    y4_train = y_train[:, 0:1] - y_train[:, 1:2]
    y4_val = y_val[:, 0:1] - y_val[:, 1:2]
    y4_test = y_test[:, 0:1] - y_test[:, 1:2]
    datasets.append({
        'name': 'Load Difference',
        'output_idx': 3,
        'X_train': data_dict['X_train'],
        'X_val': data_dict['X_val'],
        'X_test': data_dict['X_test'],
        'y_train': y4_train,
        'y_val': y4_val,
        'y_test': y4_test
    })
    
    # Dataset 5: Weighted Average (output index 4)
    # Y5 = 0.7*Y1 + 0.3*Y2 (weighted towards heating)
    y5_train = 0.7 * y_train[:, 0:1] + 0.3 * y_train[:, 1:2]
    y5_val = 0.7 * y_val[:, 0:1] + 0.3 * y_val[:, 1:2]
    y5_test = 0.7 * y_test[:, 0:1] + 0.3 * y_test[:, 1:2]
    datasets.append({
        'name': 'Weighted Load',
        'output_idx': 4,
        'X_train': data_dict['X_train'],
        'X_val': data_dict['X_val'],
        'X_test': data_dict['X_test'],
        'y_train': y5_train,
        'y_val': y5_val,
        'y_test': y5_test
    })
    
    return datasets


def create_synthetic_datasets(num_samples=500, num_datasets=5, input_dim=2, seed=SEED):
    """
    Create synthetic datasets with orthogonal/dissimilar target functions.
    
    This matches the paper's simulation approach:
    - Uses a 2D input grid (x, y) ∈ [-1, +1] × [-1, +1]
    - Generates orthonormal functions that are deliberately dissimilar
    - Tests the NN's capability of handling dissimilarities
    
    The functions are chosen to be as different as possible:
    1. f1(x,y) = sin(π*x) * cos(π*y) - oscillating pattern
    2. f2(x,y) = x^2 - y^2 - saddle surface  
    3. f3(x,y) = exp(-(x^2 + y^2)) - Gaussian bump
    4. f4(x,y) = tanh(3*x) * tanh(3*y) - step-like
    5. f5(x,y) = sin(2*π*x*y) - diagonal wave
    
    Args:
        num_samples: Number of samples to generate (will be sqrt for grid)
        num_datasets: Number of datasets (max 5)
        input_dim: Input dimension (2 for 2D grid)
        seed: Random seed
    
    Returns:
        Dictionary with data and list of dataset dicts
    """
    np.random.seed(seed)
    
    # Create 2D grid like the paper
    grid_size = int(np.sqrt(num_samples))
    x = np.linspace(-1, 1, grid_size)
    y = np.linspace(-1, 1, grid_size)
    xx, yy = np.meshgrid(x, y)
    
    # Flatten to get input samples
    X = np.column_stack([xx.flatten(), yy.flatten()])
    n_samples = len(X)
    
    # Define 5 orthogonal/dissimilar functions
    def f1(x, y):
        """Oscillating pattern"""
        return np.sin(np.pi * x) * np.cos(np.pi * y)
    
    def f2(x, y):
        """Saddle surface"""
        return x**2 - y**2
    
    def f3(x, y):
        """Gaussian bump"""
        return np.exp(-(x**2 + y**2))
    
    def f4(x, y):
        """Step-like function"""
        return np.tanh(3*x) * np.tanh(3*y)
    
    def f5(x, y):
        """Diagonal wave"""
        return np.sin(2 * np.pi * x * y)
    
    functions = [f1, f2, f3, f4, f5]
    function_names = [
        'Oscillating (sin·cos)',
        'Saddle (x²-y²)', 
        'Gaussian Bump',
        'Step-like (tanh)',
        'Diagonal Wave'
    ]
    
    # Generate targets for each function
    Y_all = []
    for func in functions[:num_datasets]:
        y_vals = func(X[:, 0], X[:, 1]).reshape(-1, 1)
        Y_all.append(y_vals)
    
    Y = np.hstack(Y_all)  # (n_samples, num_datasets)
    
    # Normalize targets
    scaler_y = StandardScaler()
    Y_scaled = scaler_y.fit_transform(Y)
    
    # Normalize inputs
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    
    # Split data
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X_scaled, Y_scaled, test_size=0.30, random_state=seed
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=0.50, random_state=seed
    )
    
    # Create data dict (similar to preprocess_data output)
    data_dict = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': Y_train,
        'y_val': Y_val,
        'y_test': Y_test,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'input_dim': input_dim,
        'num_outputs': num_datasets
    }
    
    # Create individual datasets for multi-dataset learning
    datasets = []
    for i in range(num_datasets):
        datasets.append({
            'name': function_names[i],
            'output_idx': i,
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': Y_train[:, i:i+1],
            'y_val': Y_val[:, i:i+1],
            'y_test': Y_test[:, i:i+1]
        })
    
    print(f"\nSynthetic Dataset Generated:")
    print(f"  Input: 2D grid (x,y) ∈ [-1,1]×[-1,1]")
    print(f"  Grid size: {grid_size}×{grid_size} = {n_samples} samples")
    print(f"  Train/Val/Test: {len(X_train)}/{len(X_val)}/{len(X_test)}")
    print(f"  Number of orthogonal targets: {num_datasets}")
    for i, name in enumerate(function_names[:num_datasets]):
        print(f"    Dataset {i+1}: {name}")
    
    return data_dict, datasets


def get_synthetic_feature_names():
    """Return feature names for synthetic 2D dataset."""
    return ['X coordinate', 'Y coordinate']


def get_synthetic_target_names(num_datasets=5):
    """Return target names for synthetic dataset."""
    names = [
        'Oscillating (sin·cos)',
        'Saddle (x²-y²)', 
        'Gaussian Bump',
        'Step-like (tanh)',
        'Diagonal Wave'
    ]
    return names[:num_datasets]


def create_additive_synthetic_datasets(num_samples=625, num_datasets=5, input_dim=2, seed=SEED):
    """
    Create synthetic datasets with ADDITIVE functions (KAN-friendly).
    
    All 5 targets are purely additive: f(x,y) = g(x) + h(y)
    This allows KAN to learn them exactly since KAN architecture is:
    output = sum_i g_i(x_i)
    
    Args:
        num_samples: Number of samples (will be rounded to perfect square)
        num_datasets: Number of target functions (max 5)
        input_dim: Input dimension (fixed at 2)
        seed: Random seed
        
    Returns:
        data_dict: Preprocessed data dictionary
        datasets: List of individual datasets for multi-dataset learning
    """
    np.random.seed(seed)
    
    # Create 2D grid
    grid_size = int(np.sqrt(num_samples))
    x = np.linspace(-1, 1, grid_size)
    y = np.linspace(-1, 1, grid_size)
    xx, yy = np.meshgrid(x, y)
    
    # Flatten to get input samples
    X = np.column_stack([xx.flatten(), yy.flatten()])
    n_samples = len(X)
    
    # Define 5 ADDITIVE functions: f(x,y) = g(x) + h(y)
    def f1(x, y):
        """Quadratic sum: x² + y²"""
        return x**2 + y**2
    
    def f2(x, y):
        """Saddle: x² - y² (ADDITIVE)"""
        return x**2 - y**2
    
    def f3(x, y):
        """Sine sum: sin(πx) + sin(πy)"""
        return np.sin(np.pi * x) + np.sin(np.pi * y)
    
    def f4(x, y):
        """Tanh sum: tanh(3x) + tanh(3y)"""
        return np.tanh(3*x) + np.tanh(3*y)
    
    def f5(x, y):
        """Cubic sum: x³ + y³"""
        return x**3 + y**3
    
    functions = [f1, f2, f3, f4, f5]
    function_names = [
        'Quadratic Sum (x²+y²)',
        'Saddle (x²-y²)', 
        'Sine Sum (sin+sin)',
        'Tanh Sum (tanh+tanh)',
        'Cubic Sum (x³+y³)'
    ]
    
    # Generate targets for each function
    Y_all = []
    for func in functions[:num_datasets]:
        y_vals = func(X[:, 0], X[:, 1]).reshape(-1, 1)
        Y_all.append(y_vals)
    
    Y = np.hstack(Y_all)  # (n_samples, num_datasets)
    
    # Normalize targets
    scaler_y = StandardScaler()
    Y_scaled = scaler_y.fit_transform(Y)
    
    # Normalize inputs
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    
    # Split data
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X_scaled, Y_scaled, test_size=0.30, random_state=seed
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=0.50, random_state=seed
    )
    
    # Create data dict
    data_dict = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': Y_train,
        'y_val': Y_val,
        'y_test': Y_test,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'input_dim': input_dim,
        'num_outputs': num_datasets
    }
    
    # Create individual datasets for multi-dataset learning
    datasets = []
    for i in range(num_datasets):
        datasets.append({
            'name': function_names[i],
            'output_idx': i,
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': Y_train[:, i:i+1],
            'y_val': Y_val[:, i:i+1],
            'y_test': Y_test[:, i:i+1]
        })
    
    print(f"\nADDITIVE Synthetic Dataset Generated:")
    print(f"  Input: 2D grid (x,y) ∈ [-1,1]×[-1,1]")
    print(f"  Grid size: {grid_size}×{grid_size} = {n_samples} samples")
    print(f"  Train/Val/Test: {len(X_train)}/{len(X_val)}/{len(X_test)}")
    print(f"  Number of ADDITIVE targets: {num_datasets}")
    print(f"  (All targets are f(x,y) = g(x) + h(y) - KAN can learn these!)")
    for i, name in enumerate(function_names[:num_datasets]):
        print(f"    Dataset {i+1}: {name}")
    
    return data_dict, datasets


def get_additive_synthetic_target_names(num_datasets=5):
    """Return target names for additive synthetic dataset."""
    names = [
        'Quadratic Sum (x²+y²)',
        'Saddle (x²-y²)', 
        'Sine Sum (sin+sin)',
        'Tanh Sum (tanh+tanh)',
        'Cubic Sum (x³+y³)'
    ]
    return names[:num_datasets]


def create_dataloaders(data_dict, batch_size=32):
    """
    Create PyTorch DataLoaders for training, validation, and testing.
    
    Args:
        data_dict: Dictionary from preprocess_data()
        batch_size: Batch size for DataLoaders
    
    Returns:
        Dictionary containing DataLoaders
    """
    train_dataset = EnergyEfficiencyDataset(data_dict['X_train'], data_dict['y_train'])
    val_dataset = EnergyEfficiencyDataset(data_dict['X_val'], data_dict['y_val'])
    test_dataset = EnergyEfficiencyDataset(data_dict['X_test'], data_dict['y_test'])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }


def get_feature_names():
    """Return feature names for the Energy Efficiency dataset."""
    return [
        'Relative Compactness',
        'Surface Area',
        'Wall Area',
        'Roof Area',
        'Overall Height',
        'Orientation',
        'Glazing Area',
        'Glazing Area Distribution'
    ]


def get_target_names():
    """Return target names for the Energy Efficiency dataset."""
    return ['Heating Load', 'Cooling Load']


if __name__ == '__main__':
    # Test data loading
    print("Loading Energy Efficiency dataset...")
    X, y, feature_cols, target_cols = load_data()
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Features: {feature_cols}")
    print(f"Targets: {target_cols}")
    
    # Preprocess
    data = preprocess_data(X, y)
    print(f"\nTrain size: {len(data['X_train'])}")
    print(f"Val size: {len(data['X_val'])}")
    print(f"Test size: {len(data['X_test'])}")
    
    # Create multiple datasets
    datasets = create_multiple_datasets(data)
    print(f"\nNumber of datasets for multi-task learning: {len(datasets)}")
    for i, ds in enumerate(datasets):
        print(f"  Dataset {i+1}: {ds['name']}")
