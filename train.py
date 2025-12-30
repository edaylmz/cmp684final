"""
Training Module for Energy Forecasting Models

Supports training with both standard optimizers and Modified LM optimizer.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
import time
import os

from models import MLP, KAN, SimpleKAN
from modified_lm_optimizer import SimplifiedLMOptimizer, ProperLMOptimizer, train_with_proper_lm

# Set seeds
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def train_standard(model: nn.Module,
                   train_loader,
                   val_loader,
                   num_epochs: int = 300,
                   lr: float = 1e-3,
                   device: str = 'cpu',
                   verbose: bool = True) -> Dict:
    """
    Train model with standard Adam/AdamW optimizer.
    
    Args:
        model: PyTorch model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        num_epochs: Number of epochs
        lr: Learning rate
        device: Device
        verbose: Print progress
    
    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'lr': []
    }
    
    best_val_loss = float('inf')
    best_model_state = None
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        
        val_loss /= len(val_loader.dataset)
        
        # Update scheduler
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['lr'].append(current_lr)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        
        if verbose and (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, LR: {current_lr:.6f}")
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    elapsed = time.time() - start_time
    history['training_time'] = elapsed
    history['best_val_loss'] = best_val_loss
    
    if verbose:
        print(f"\nTraining completed in {elapsed:.2f}s")
        print(f"Best validation loss: {best_val_loss:.6f}")
    
    return history


def train_modified_lm(model: nn.Module,
                      datasets: List[Dict[str, torch.Tensor]],
                      val_datasets: List[Dict[str, torch.Tensor]],
                      masks: List[torch.Tensor],
                      output_indices: List[int] = None,
                      num_epochs: int = 300,
                      lr: float = 5e-4,
                      mu: float = 0.01,
                      device: str = 'cpu',
                      verbose: bool = True,
                      use_proper_lm: bool = True) -> Dict:
    """
    Train model with Modified Levenberg-Marquardt optimizer.
    
    Implements simultaneous learning of multiple datasets with masking
    using proper Jacobian-based LM updates.
    
    Args:
        model: PyTorch model
        datasets: List of training datasets
        val_datasets: List of validation datasets
        masks: List of mask tensors
        output_indices: List of output indices (which output column each dataset targets)
        num_epochs: Number of epochs
        lr: Learning rate (only used if use_proper_lm=False)
        mu: Initial damping factor for LM
        device: Device
        verbose: Print progress
        use_proper_lm: If True, use proper Jacobian-based LM; else use simplified
    
    Returns:
        Dictionary with training history
    """
    # Default output indices: dataset 0 -> output 0, dataset 1 -> output 1, etc.
    if output_indices is None:
        output_indices = list(range(len(datasets)))
    
    if use_proper_lm:
        # Use proper Jacobian-based LM optimizer
        return train_with_proper_lm(
            model=model,
            datasets=datasets,
            val_datasets=val_datasets,
            masks=masks,
            output_indices=output_indices,
            num_epochs=num_epochs,
            mu_init=mu,
            device=device,
            verbose=verbose
        )
    else:
        # Use simplified gradient-based optimizer (fallback)
        model = model.to(device)
        optimizer = SimplifiedLMOptimizer(model, lr=lr, mu=mu, device=device)
        criterion = nn.MSELoss()
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'per_dataset_train_loss': [],
            'per_dataset_val_loss': []
        }
        
        best_val_loss = float('inf')
        best_model_state = None
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            # Training step with output indices
            train_loss = optimizer.step(datasets, masks, criterion, output_indices)
            
            # Compute per-dataset losses
            model.eval()
            per_dataset_train = []
            per_dataset_val = []
            
            with torch.no_grad():
                for ds, out_idx in zip(datasets, output_indices):
                    X = ds['X'].to(device)
                    y = ds['y'].to(device)
                    y_pred = model(X)
                    y_pred_col = y_pred[:, out_idx:out_idx+1]
                    loss = criterion(y_pred_col, y).item()
                    per_dataset_train.append(loss)
                
                val_loss = 0.0
                for ds, out_idx in zip(val_datasets, output_indices):
                    X = ds['X'].to(device)
                    y = ds['y'].to(device)
                    y_pred = model(X)
                    y_pred_col = y_pred[:, out_idx:out_idx+1]
                    loss = criterion(y_pred_col, y).item()
                    per_dataset_val.append(loss)
                    val_loss += loss
                val_loss /= len(val_datasets)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['per_dataset_train_loss'].append(per_dataset_train)
            history['per_dataset_val_loss'].append(per_dataset_val)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            
            if verbose and (epoch + 1) % 50 == 0:
                print(f"Epoch {epoch+1}/{num_epochs} - "
                      f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        elapsed = time.time() - start_time
        history['training_time'] = elapsed
        history['best_val_loss'] = best_val_loss
        
        if verbose:
            print(f"\nTraining completed in {elapsed:.2f}s")
            print(f"Best validation loss: {best_val_loss:.6f}")
        
        return history


def save_model(model: nn.Module, path: str, history: Dict = None):
    """Save model and training history."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'history': history
    }
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")


def load_model(model: nn.Module, path: str) -> Dict:
    """Load model and training history."""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    return checkpoint.get('history', {})


if __name__ == '__main__':
    from data_loader import load_data, preprocess_data, create_dataloaders, create_multiple_datasets
    
    print("Loading data...")
    X, y, _, _ = load_data()
    data = preprocess_data(X, y)
    loaders = create_dataloaders(data)
    
    print("\nTraining MLP with Adam...")
    mlp = MLP(input_dim=8, hidden_dim=64, output_dim=2)
    history_mlp = train_standard(mlp, loaders['train'], loaders['val'], num_epochs=100)
    
    print("\nTraining KAN with Modified LM...")
    kan = SimpleKAN(input_dim=8, output_dim=2, num_basis=20)
    
    # Create multi-dataset format
    datasets = create_multiple_datasets(data)
    train_datasets = [{'X': torch.FloatTensor(ds['X_train']), 'y': torch.FloatTensor(ds['y_train'])} 
                      for ds in datasets]
    val_datasets = [{'X': torch.FloatTensor(ds['X_val']), 'y': torch.FloatTensor(ds['y_val'])} 
                    for ds in datasets]
    
    # Generate masks
    optimizer = SimplifiedLMOptimizer(kan)
    masks = optimizer.generate_masks(num_datasets=len(datasets))
    
    history_kan = train_modified_lm(kan, train_datasets, val_datasets, masks, num_epochs=100)
