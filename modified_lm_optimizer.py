"""
Modified Levenberg-Marquardt Optimizer - Proper Jacobian-Based Implementation

Implementation of the Modified LM algorithm for simultaneous learning of 
multiple datasets with masking, based on the paper:
"A Modified Levenberg Marquardt Algorithm for Simultaneous Learning of Multiple Datasets"
by M.Ö. Efe et al., IEEE TCAS-II, 2024

This version implements PROPER Jacobian computation for the LM update:
    w(t+1) = w(t) - (μI + J_F^T J_F)^{-1} J_F^T E_F
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional

# Set seed for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


class ProperLMOptimizer:
    """
    Proper Levenberg-Marquardt Optimizer with full Jacobian computation.
    
    Implements the true LM update rule:
        w(t+1) = w(t) - (μI + J^T J)^{-1} J^T E
    
    For multi-dataset learning with masks:
        w(t+1) = w(t) - (μI + J_F^T J_F)^{-1} J_F^T E_F
    
    Where J_F is the concatenated masked Jacobian for all datasets.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 mu_init: float = 1.0,
                 mu_factor: float = 2.0,
                 mu_max: float = 1e10,
                 mu_min: float = 1e-10,
                 lr_scale: float = 0.1,
                 device: str = 'cpu'):
        """
        Initialize the LM optimizer.
        
        Args:
            model: PyTorch model to optimize
            mu_init: Initial damping parameter (higher = more stable, slower)
            mu_factor: Factor to increase/decrease mu
            mu_max: Maximum value for mu
            mu_min: Minimum value for mu
            lr_scale: Scale factor for update step (0.1 = 10% of computed delta)
            device: Device to run computations on
        """
        self.model = model
        self.device = device
        self.mu = mu_init
        self.mu_factor = mu_factor
        self.mu_max = mu_max
        self.mu_min = mu_min
        self.lr_scale = lr_scale
        
        # Get model parameters info
        self.param_shapes = []
        self.param_names = []
        self.num_params = 0
        
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.param_shapes.append(p.shape)
                self.param_names.append(name)
                self.num_params += p.numel()
        
        print(f"LM Optimizer initialized with {self.num_params} parameters")
        
        # Previous loss for adaptive mu
        self.prev_loss = float('inf')
    
    def _flatten_params(self) -> torch.Tensor:
        """Get all parameters as a flat vector."""
        params = []
        for p in self.model.parameters():
            if p.requires_grad:
                params.append(p.data.view(-1))
        return torch.cat(params).to(self.device)
    
    def _unflatten_params(self, flat_params: torch.Tensor):
        """Set model parameters from flat vector."""
        idx = 0
        for p in self.model.parameters():
            if p.requires_grad:
                numel = p.numel()
                p.data.copy_(flat_params[idx:idx+numel].view(p.shape))
                idx += numel
    
    def _compute_jacobian_for_sample(self, x: torch.Tensor, output_idx: int = None) -> torch.Tensor:
        """
        Compute Jacobian row for a single input sample.
        
        J[k, i] = ∂y_k / ∂w_i
        
        Args:
            x: Single input sample (1, input_dim) or (input_dim,)
            output_idx: If specified, only compute for this output
        
        Returns:
            Jacobian for this sample: (num_outputs, num_params) or (1, num_params)
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        x = x.to(self.device)
        
        # Forward pass
        self.model.zero_grad()
        y = self.model(x)  # (1, num_outputs)
        
        num_outputs = y.shape[1]
        
        if output_idx is not None:
            # Only compute for specified output
            outputs_to_compute = [output_idx]
        else:
            outputs_to_compute = range(num_outputs)
        
        jacobian_rows = []
        
        for k in outputs_to_compute:
            # Compute gradient of output k w.r.t. all parameters
            self.model.zero_grad()
            y = self.model(x)
            y[0, k].backward(retain_graph=True)
            
            # Collect gradients
            grad_row = []
            for p in self.model.parameters():
                if p.requires_grad:
                    if p.grad is not None:
                        grad_row.append(p.grad.view(-1).clone())
                    else:
                        grad_row.append(torch.zeros(p.numel(), device=self.device))
            
            jacobian_rows.append(torch.cat(grad_row))
        
        return torch.stack(jacobian_rows)  # (num_outputs or 1, num_params)
    
    def _compute_full_jacobian(self, 
                               X: torch.Tensor, 
                               y_target: torch.Tensor,
                               output_idx: int = None,
                               mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute full Jacobian matrix and error vector.
        
        For P samples with K outputs:
            J has shape (P*K, N) where N = num_params
            E has shape (P*K,)
        
        Args:
            X: Input data (P, input_dim)
            y_target: Target data (P, K) or (P, 1)
            output_idx: If specified, only use this output column
            mask: Optional parameter mask (N,)
        
        Returns:
            J: Jacobian matrix
            E: Error vector
        """
        P = X.shape[0]
        X = X.to(self.device)
        y_target = y_target.to(self.device)
        
        # Forward pass to get predictions
        with torch.no_grad():
            y_pred = self.model(X)
        
        # Determine which outputs to use
        if output_idx is not None:
            y_pred_used = y_pred[:, output_idx:output_idx+1]
            K = 1
        else:
            y_pred_used = y_pred
            K = y_pred.shape[1]
        
        # Compute error
        error = (y_target - y_pred_used).view(-1)  # (P*K,)
        
        # Compute Jacobian row by row
        jacobian_rows = []
        
        for p in range(P):
            x_sample = X[p:p+1]
            J_sample = self._compute_jacobian_for_sample(x_sample, output_idx)  # (K, N)
            jacobian_rows.append(J_sample)
        
        J = torch.cat(jacobian_rows, dim=0)  # (P*K, N)
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.to(self.device)
            J = J * mask.unsqueeze(0)
        
        return J, error
    
    def compute_loss(self, X: torch.Tensor, y: torch.Tensor, output_idx: int = None) -> float:
        """Compute MSE loss."""
        X = X.to(self.device)
        y = y.to(self.device)
        
        with torch.no_grad():
            y_pred = self.model(X)
            if output_idx is not None:
                y_pred = y_pred[:, output_idx:output_idx+1]
            loss = ((y - y_pred) ** 2).mean().item()
        
        return loss
    
    def step_single(self, X: torch.Tensor, y: torch.Tensor) -> float:
        """
        Perform one LM optimization step for a single dataset.
        
        Args:
            X: Input data (P, input_dim)
            y: Target data (P, num_outputs)
        
        Returns:
            Loss value after update
        """
        # Compute Jacobian and error
        J, E = self._compute_full_jacobian(X, y)
        
        # Current loss
        current_loss = (E ** 2).mean().item()
        
        # LM update: Δw = (μI + J^T J)^{-1} J^T E
        N = self.num_params
        I = torch.eye(N, device=self.device)
        
        JTJ = J.T @ J
        JTE = J.T @ E
        
        # Solve (μI + J^T J) Δw = J^T E
        H = self.mu * I + JTJ
        
        try:
            # Try Cholesky decomposition (faster, numerically stable)
            L = torch.linalg.cholesky(H)
            delta = torch.cholesky_solve(JTE.unsqueeze(1), L).squeeze(1)
        except:
            # Fallback to pseudo-inverse
            delta = torch.linalg.lstsq(H, JTE).solution
        
        # Save current parameters
        old_params = self._flatten_params()
        
        # Update parameters with learning rate scaling
        new_params = old_params + self.lr_scale * delta
        self._unflatten_params(new_params)
        
        # Compute new loss
        new_loss = self.compute_loss(X, y)
        
        # Adaptive mu update
        if new_loss < current_loss:
            # Accept update, decrease mu (more like Gauss-Newton)
            self.mu = max(self.mu / self.mu_factor, self.mu_min)
            self.prev_loss = new_loss
            return new_loss
        else:
            # Reject update, increase mu (more like gradient descent)
            self._unflatten_params(old_params)
            self.mu = min(self.mu * self.mu_factor, self.mu_max)
            return current_loss
    
    def step_multi_dataset(self,
                           datasets: List[Dict[str, torch.Tensor]],
                           masks: List[torch.Tensor],
                           output_indices: List[int]) -> float:
        """
        Perform one LM step for multiple datasets with masking.
        
        Implements Algorithm 2 from the paper:
        1. For each dataset d with mask m_d:
           - Compute J_d with masked gradients
           - Compute E_d (error vector)
        2. Concatenate: J_F = [J_1; J_2; ...; J_D], E_F = [E_1; ...; E_D]
        3. Update: w(t+1) = w(t) - (μI + J_F^T J_F)^{-1} J_F^T E_F
        
        Args:
            datasets: List of {'X': tensor, 'y': tensor}
            masks: List of mask tensors (one per dataset)
            output_indices: Which output column each dataset targets
        
        Returns:
            Combined loss after update
        """
        D = len(datasets)
        
        # Collect Jacobians and errors for all datasets
        J_list = []
        E_list = []
        
        for d in range(D):
            X = datasets[d]['X'].to(self.device)
            y = datasets[d]['y'].to(self.device)
            mask = masks[d].to(self.device)
            out_idx = output_indices[d]
            
            J_d, E_d = self._compute_full_jacobian(X, y, output_idx=out_idx, mask=mask)
            J_list.append(J_d)
            E_list.append(E_d)
        
        # Concatenate to form J_F and E_F
        J_F = torch.cat(J_list, dim=0)
        E_F = torch.cat(E_list, dim=0)
        
        # Current combined loss
        current_loss = (E_F ** 2).mean().item()
        
        # LM update
        N = self.num_params
        I = torch.eye(N, device=self.device)
        
        JTJ = J_F.T @ J_F
        JTE = J_F.T @ E_F
        
        # Solve (μI + J_F^T J_F) Δw = J_F^T E_F
        H = self.mu * I + JTJ
        
        try:
            L = torch.linalg.cholesky(H)
            delta = torch.cholesky_solve(JTE.unsqueeze(1), L).squeeze(1)
        except:
            delta = torch.linalg.lstsq(H, JTE).solution
        
        # Save current parameters
        old_params = self._flatten_params()
        
        # Update parameters with learning rate scaling
        new_params = old_params + self.lr_scale * delta
        self._unflatten_params(new_params)
        
        # Compute new loss
        new_loss = 0.0
        for d in range(D):
            X = datasets[d]['X'].to(self.device)
            y = datasets[d]['y'].to(self.device)
            out_idx = output_indices[d]
            new_loss += self.compute_loss(X, y, out_idx)
        new_loss /= D
        
        # Adaptive mu update
        if new_loss < current_loss:
            self.mu = max(self.mu / self.mu_factor, self.mu_min)
            self.prev_loss = new_loss
            return new_loss
        else:
            self._unflatten_params(old_params)
            self.mu = min(self.mu * self.mu_factor, self.mu_max)
            return current_loss
    
    def generate_masks(self, num_datasets: int, threshold: float = 0.3) -> List[torch.Tensor]:
        """
        Generate random masks for multiple datasets.
        
        From the paper: m_d[i] = 1 if u >= threshold, else 0
        where u ~ Uniform(0, 1)
        
        Ensures every parameter is active in at least one dataset.
        """
        masks = []
        for _ in range(num_datasets):
            u = torch.rand(self.num_params)
            mask = (u >= threshold).float()
            masks.append(mask)
        
        # Ensure every parameter is active in at least one dataset
        combined = torch.stack(masks).sum(dim=0)
        inactive = (combined == 0).nonzero(as_tuple=True)[0]
        
        for idx in inactive:
            # Randomly assign to one dataset
            d = torch.randint(0, num_datasets, (1,)).item()
            masks[d][idx] = 1.0
        
        return masks


def train_with_proper_lm(model: nn.Module,
                         datasets: List[Dict[str, torch.Tensor]],
                         val_datasets: List[Dict[str, torch.Tensor]],
                         masks: List[torch.Tensor],
                         output_indices: List[int],
                         num_epochs: int = 300,
                         mu_init: float = 1.0,
                         lr_scale: float = 0.1,
                         device: str = 'cpu',
                         verbose: bool = True,
                         patience: int = 20,
                         lr_decay_factor: float = 0.5) -> Dict:
    """
    Train model using proper Jacobian-based LM optimizer.
    
    Args:
        model: PyTorch model
        datasets: List of training datasets
        val_datasets: List of validation datasets
        masks: List of mask tensors
        output_indices: Output index for each dataset
        num_epochs: Number of epochs
        mu_init: Initial damping parameter (higher = more stable)
        lr_scale: Learning rate scale (0.1 = 10% of computed delta)
        device: Device
        verbose: Print progress
        patience: Epochs to wait before reducing lr_scale on plateau
        lr_decay_factor: Factor to multiply lr_scale when plateau detected
    
    Returns:
        Training history dictionary
    """
    import time
    
    model = model.to(device)
    optimizer = ProperLMOptimizer(model, mu_init=mu_init, lr_scale=lr_scale, device=device)
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'mu': [],
        'lr_scale': []
    }
    
    best_val_loss = float('inf')
    best_model_state = None
    
    # For plateau detection (lr_scale reduction)
    plateau_best = float('inf')
    plateau_counter = 0
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Training step
        train_loss = optimizer.step_multi_dataset(datasets, masks, output_indices)
        
        # Validation loss
        val_loss = 0.0
        for d in range(len(val_datasets)):
            X = val_datasets[d]['X'].to(device)
            y = val_datasets[d]['y'].to(device)
            out_idx = output_indices[d]
            val_loss += optimizer.compute_loss(X, y, out_idx)
        val_loss /= len(val_datasets)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['mu'].append(optimizer.mu)
        history['lr_scale'].append(optimizer.lr_scale)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        
        # Plateau detection for lr_scale reduction
        if val_loss < plateau_best - 1e-6:
            plateau_best = val_loss
            plateau_counter = 0
        else:
            plateau_counter += 1
            if plateau_counter >= patience:
                old_lr = optimizer.lr_scale
                optimizer.lr_scale *= lr_decay_factor
                optimizer.lr_scale = max(optimizer.lr_scale, 1e-6)  # minimum lr_scale
                if verbose and old_lr != optimizer.lr_scale:
                    print(f"  -> lr_scale reduced: {old_lr:.4f} -> {optimizer.lr_scale:.4f}")
                plateau_counter = 0
                plateau_best = val_loss
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train: {train_loss:.6f}, Val: {val_loss:.6f}, μ: {optimizer.mu:.2e}")
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    elapsed = time.time() - start_time
    history['training_time'] = elapsed
    history['best_val_loss'] = best_val_loss
    
    if verbose:
        print(f"\nTraining completed in {elapsed:.2f}s")
        print(f"Best validation loss: {best_val_loss:.6f}")
    
    return history


# Keep the simplified optimizer for backward compatibility
class SimplifiedLMOptimizer:
    """Simplified LM optimizer (gradient-based approximation)."""
    
    def __init__(self, model: nn.Module, lr: float = 5e-4, mu: float = 1e-3, device: str = 'cpu'):
        self.model = model
        self.lr = lr
        self.mu = mu
        self.device = device
        self.num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    def generate_masks(self, num_datasets: int, threshold: float = 0.3) -> List[torch.Tensor]:
        masks = []
        for _ in range(num_datasets):
            mask = (torch.rand(self.num_params) >= threshold).float().to(self.device)
            masks.append(mask)
        combined = torch.stack(masks).sum(dim=0)
        inactive = (combined == 0).nonzero(as_tuple=True)[0]
        for idx in inactive:
            masks[torch.randint(0, num_datasets, (1,)).item()][idx] = 1.0
        return masks
    
    def _apply_mask_to_gradients(self, mask: torch.Tensor):
        idx = 0
        for p in self.model.parameters():
            if p.requires_grad and p.grad is not None:
                numel = p.numel()
                mask_slice = mask[idx:idx+numel].view(p.shape)
                p.grad.mul_(mask_slice)
                idx += numel
    
    def step(self, datasets, masks, criterion=None, output_indices=None):
        if criterion is None:
            criterion = nn.MSELoss()
        if output_indices is None:
            output_indices = [None] * len(datasets)
        
        total_loss = 0.0
        accumulated_grads = {name: torch.zeros_like(p) 
                            for name, p in self.model.named_parameters() if p.requires_grad}
        
        for ds, mask, out_idx in zip(datasets, masks, output_indices):
            X = ds['X'].to(self.device)
            y = ds['y'].to(self.device)
            
            self.model.zero_grad()
            y_pred = self.model(X)
            
            if out_idx is not None:
                y_pred_for_loss = y_pred[:, out_idx:out_idx+1]
            else:
                y_pred_for_loss = y_pred
            
            loss = criterion(y_pred_for_loss, y)
            loss.backward()
            self._apply_mask_to_gradients(mask)
            
            for name, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    accumulated_grads[name] += p.grad.clone()
            
            total_loss += loss.item()
        
        num_datasets = len(datasets)
        for name in accumulated_grads:
            accumulated_grads[name] /= num_datasets
        
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    update = accumulated_grads[name] / (1 + self.mu)
                    p.data -= self.lr * update
        
        return total_loss / num_datasets


if __name__ == '__main__':
    from models import SimpleKAN
    
    print("Testing Proper LM Optimizer...")
    
    # Create simple model
    model = SimpleKAN(input_dim=8, output_dim=2, num_basis=10)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create optimizer
    optimizer = ProperLMOptimizer(model, mu_init=0.01, device=device)
    
    # Generate masks for 2 datasets
    masks = optimizer.generate_masks(num_datasets=2, threshold=0.3)
    print(f"Mask 1: {masks[0].sum().item():.0f}/{len(masks[0])} active")
    print(f"Mask 2: {masks[1].sum().item():.0f}/{len(masks[1])} active")
    
    # Test with dummy data
    datasets = [
        {'X': torch.randn(50, 8), 'y': torch.randn(50, 1)},
        {'X': torch.randn(50, 8), 'y': torch.randn(50, 1)}
    ]
    
    print("\nRunning 5 LM steps...")
    for i in range(5):
        loss = optimizer.step_multi_dataset(datasets, masks, output_indices=[0, 1])
        print(f"  Step {i+1}: Loss = {loss:.6f}, μ = {optimizer.mu:.2e}")
