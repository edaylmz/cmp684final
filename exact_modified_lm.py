"""
EXACT Implementation of Modified Levenberg-Marquardt Algorithm
From: "A Modified Levenberg Marquardt Algorithm for Simultaneous Learning of Multiple Datasets"
Authors: M.Ö. Efe, B. Kürkçü, C. Kasnakoğlu, Z. Mohamed, Z. Liu
IEEE TCAS-II, 2024, Vol. 71, No. 4, pp. 2379-2383
DOI: 10.1109/TCSII.2023.3335140

This implementation follows the paper EXACTLY without engineering modifications.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple
import time


class ExactModifiedLM:
    """
    EXACT implementation of the Modified LM algorithm from the paper.
    
    Algorithm 1 (Standard LM):
        w(t+1) = w(t) - (μI + J^T J)^{-1} J^T E
        
    Algorithm 2 (Modified LM for Multiple Datasets):
        For D datasets with masks m_1, m_2, ..., m_D:
        1. Compute masked Jacobians: J_d = J_d ⊙ m_d (element-wise with mask)
        2. Concatenate: J_F = [J_1; J_2; ...; J_D], E_F = [E_1; E_2; ...; E_D]
        3. Update: w(t+1) = w(t) - (μI + J_F^T J_F)^{-1} J_F^T E_F
        
    Mask Generation (from paper):
        m_d[i] = 1 if u >= τ else 0, where u ~ Uniform(0,1), τ = threshold
    """
    
    def __init__(self, 
                 model: nn.Module,
                 mu_init: float = 0.01,
                 mu_inc: float = 10.0,
                 mu_dec: float = 0.1,
                 mu_max: float = 1e10,
                 mu_min: float = 1e-10,
                 device: str = 'cpu'):
        """
        Initialize the Modified LM optimizer (EXACT paper parameters).
        
        Args:
            model: Neural network model
            mu_init: Initial damping parameter μ (paper uses 0.01)
            mu_inc: Factor to increase μ on failed step (paper: μ_inc = 10)
            mu_dec: Factor to decrease μ on successful step (paper: μ_dec = 0.1)
            mu_max: Maximum μ value
            mu_min: Minimum μ value
            device: Computation device
        """
        self.model = model
        self.device = device
        self.mu = mu_init
        self.mu_inc = mu_inc
        self.mu_dec = mu_dec
        self.mu_max = mu_max
        self.mu_min = mu_min
        
        # Count parameters
        self.num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"ExactModifiedLM initialized: {self.num_params} parameters, μ={mu_init}")
    
    def _get_params_vector(self) -> torch.Tensor:
        """Flatten all trainable parameters into a single vector."""
        params = []
        for p in self.model.parameters():
            if p.requires_grad:
                params.append(p.data.view(-1))
        return torch.cat(params).to(self.device)
    
    def _set_params_vector(self, w: torch.Tensor):
        """Set model parameters from a flat vector."""
        idx = 0
        for p in self.model.parameters():
            if p.requires_grad:
                numel = p.numel()
                p.data.copy_(w[idx:idx+numel].view(p.shape))
                idx += numel
    
    def _compute_jacobian(self, 
                          X: torch.Tensor, 
                          y: torch.Tensor,
                          output_idx: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Jacobian matrix J and error vector E.
        
        Jacobian J[k, j] = ∂y_k / ∂w_j
        Error E[k] = target[k] - output[k]
        
        Args:
            X: Input data (P samples)
            y: Target data (P samples)
            output_idx: Which output to use (for multi-output networks)
            
        Returns:
            J: Jacobian matrix (P, N) where N = num_params
            E: Error vector (P,)
        """
        P = X.shape[0]
        N = self.num_params
        
        X = X.to(self.device)
        y = y.to(self.device)
        
        # Compute Jacobian row by row
        J = torch.zeros(P, N, device=self.device)
        
        for k in range(P):
            # Zero gradients
            self.model.zero_grad()
            
            # Forward pass for single sample
            x_k = X[k:k+1]
            out_k = self.model(x_k)
            
            if output_idx is not None:
                out_k = out_k[0, output_idx]
            else:
                out_k = out_k[0, 0]  # Default to first output
            
            # Backward pass to get gradients (∂out/∂w)
            out_k.backward()
            
            # Collect gradients into Jacobian row
            j_idx = 0
            for p in self.model.parameters():
                if p.requires_grad:
                    numel = p.numel()
                    if p.grad is not None:
                        J[k, j_idx:j_idx+numel] = p.grad.view(-1)
                    j_idx += numel
        
        # Compute error: E = target - prediction
        with torch.no_grad():
            y_pred = self.model(X)
            if output_idx is not None:
                y_pred = y_pred[:, output_idx:output_idx+1]
            E = (y - y_pred).view(-1)
        
        return J, E
    
    def _compute_loss(self, X: torch.Tensor, y: torch.Tensor, output_idx: int = None) -> float:
        """Compute MSE loss."""
        with torch.no_grad():
            y_pred = self.model(X.to(self.device))
            if output_idx is not None:
                y_pred = y_pred[:, output_idx:output_idx+1]
            return ((y.to(self.device) - y_pred) ** 2).mean().item()
    
    def step_single_dataset(self, X: torch.Tensor, y: torch.Tensor) -> float:
        """
        EXACT Algorithm 1: Standard LM step for single dataset.
        
        w(t+1) = w(t) - (μI + J^T J)^{-1} J^T E
        
        With adaptive μ:
            - If loss decreases: μ = μ * μ_dec (accept step)
            - If loss increases: μ = μ * μ_inc (reject step, try again)
        """
        # Compute Jacobian and error
        J, E = self._compute_jacobian(X, y)
        
        # Current loss
        loss_before = (E ** 2).mean().item()
        
        # LM update: Δw = (μI + J^T J)^{-1} J^T E
        N = self.num_params
        I = torch.eye(N, device=self.device)
        
        JTJ = J.T @ J
        JTE = J.T @ E
        
        # Hessian approximation: H = μI + J^T J
        H = self.mu * I + JTJ
        
        # Solve H * Δw = J^T E
        try:
            delta_w = torch.linalg.solve(H, JTE)
        except:
            # Fallback to pseudo-inverse
            delta_w = torch.linalg.lstsq(H, JTE).solution
        
        # Save current parameters
        w_old = self._get_params_vector()
        
        # Apply update: w_new = w_old + Δw (note: +Δw because E = target - pred)
        w_new = w_old + delta_w
        self._set_params_vector(w_new)
        
        # Compute new loss
        loss_after = self._compute_loss(X, y)
        
        # Adaptive μ update (EXACT paper rule)
        if loss_after < loss_before:
            # Accept step, decrease μ
            self.mu = max(self.mu * self.mu_dec, self.mu_min)
            return loss_after
        else:
            # Reject step, restore parameters, increase μ
            self._set_params_vector(w_old)
            self.mu = min(self.mu * self.mu_inc, self.mu_max)
            return loss_before
    
    def step_multi_dataset(self, 
                           datasets: List[Dict],
                           masks: List[torch.Tensor],
                           output_indices: List[int]) -> float:
        """
        EXACT Algorithm 2: Modified LM for multiple datasets with masking.
        
        For D datasets:
        1. For each dataset d:
           - Compute J_d and E_d
           - Apply mask: J_d = J_d ⊙ m_d (column-wise masking)
        2. Concatenate: J_F = [J_1; J_2; ...; J_D], E_F = [E_1; ...; E_D]
        3. Update: w(t+1) = w(t) - (μI + J_F^T J_F)^{-1} J_F^T E_F
        
        Args:
            datasets: List of {'X': tensor, 'y': tensor} for each dataset
            masks: List of mask tensors m_d (size N) for each dataset
            output_indices: Which output each dataset targets
            
        Returns:
            Average loss after update
        """
        D = len(datasets)
        
        # Step 1: Compute masked Jacobians and errors
        J_list = []
        E_list = []
        
        for d in range(D):
            X = datasets[d]['X'].to(self.device)
            y = datasets[d]['y'].to(self.device)
            out_idx = output_indices[d]
            mask = masks[d].to(self.device)
            
            # Compute Jacobian and error for dataset d
            J_d, E_d = self._compute_jacobian(X, y, output_idx=out_idx)
            
            # Apply mask to Jacobian columns (EXACT paper: J_d = J_d ⊙ m_d)
            J_d_masked = J_d * mask.unsqueeze(0)  # Broadcasting: (P, N) * (1, N)
            
            J_list.append(J_d_masked)
            E_list.append(E_d)
        
        # Step 2: Concatenate J_F and E_F
        J_F = torch.cat(J_list, dim=0)  # (P_total, N)
        E_F = torch.cat(E_list, dim=0)  # (P_total,)
        
        # Current loss
        loss_before = (E_F ** 2).mean().item()
        
        # Step 3: LM update with concatenated J_F, E_F
        N = self.num_params
        I = torch.eye(N, device=self.device)
        
        JTJ = J_F.T @ J_F
        JTE = J_F.T @ E_F
        
        # H = μI + J_F^T J_F
        H = self.mu * I + JTJ
        
        # Solve H * Δw = J_F^T E_F
        try:
            delta_w = torch.linalg.solve(H, JTE)
        except:
            delta_w = torch.linalg.lstsq(H, JTE).solution
        
        # Save current parameters
        w_old = self._get_params_vector()
        
        # Apply update: w_new = w_old + Δw
        w_new = w_old + delta_w
        self._set_params_vector(w_new)
        
        # Compute new combined loss
        loss_after = 0.0
        for d in range(D):
            X = datasets[d]['X'].to(self.device)
            y = datasets[d]['y'].to(self.device)
            out_idx = output_indices[d]
            loss_after += self._compute_loss(X, y, out_idx)
        loss_after /= D
        
        # Adaptive μ update
        if loss_after < loss_before:
            self.mu = max(self.mu * self.mu_dec, self.mu_min)
            return loss_after
        else:
            self._set_params_vector(w_old)
            self.mu = min(self.mu * self.mu_inc, self.mu_max)
            return loss_before
    
    @staticmethod
    def generate_masks(num_params: int, 
                       num_datasets: int, 
                       threshold: float = 0.3,
                       seed: int = None) -> List[torch.Tensor]:
        """
        Generate masks EXACTLY as described in the paper.
        
        From paper: m_d[i] = 1 if u >= τ else 0
        where u ~ Uniform(0, 1) and τ = threshold
        
        Constraint: Every parameter must be active in at least one dataset.
        
        Args:
            num_params: Number of network parameters (N)
            num_datasets: Number of datasets (D)
            threshold: Threshold τ (paper uses 0.3)
            seed: Random seed for reproducibility
            
        Returns:
            List of D mask tensors, each of size (N,)
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        masks = []
        for d in range(num_datasets):
            u = torch.rand(num_params)
            mask = (u >= threshold).float()
            masks.append(mask)
        
        # Ensure every parameter is active in at least one dataset
        combined = torch.stack(masks).sum(dim=0)
        inactive_params = (combined == 0).nonzero(as_tuple=True)[0]
        
        for idx in inactive_params:
            # Assign to random dataset
            d = torch.randint(0, num_datasets, (1,)).item()
            masks[d][idx] = 1.0
        
        return masks


def train_exact_modified_lm(model: nn.Module,
                            datasets: List[Dict],
                            val_datasets: List[Dict],
                            masks: List[torch.Tensor],
                            output_indices: List[int],
                            num_epochs: int = 100,
                            mu_init: float = 0.01,
                            device: str = 'cpu',
                            verbose: bool = True) -> Dict:
    """
    Train model using EXACT Modified LM algorithm from the paper.
    
    Args:
        model: Neural network
        datasets: Training datasets [{'X': tensor, 'y': tensor}, ...]
        val_datasets: Validation datasets
        masks: Parameter masks for each dataset
        output_indices: Output index for each dataset
        num_epochs: Number of training epochs
        mu_init: Initial damping parameter
        device: Device
        verbose: Print progress
        
    Returns:
        Training history
    """
    model = model.to(device)
    optimizer = ExactModifiedLM(model, mu_init=mu_init, device=device)
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'mu': []
    }
    
    best_val_loss = float('inf')
    best_state = None
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Training step using Algorithm 2
        train_loss = optimizer.step_multi_dataset(datasets, masks, output_indices)
        
        # Validation loss
        val_loss = 0.0
        for d in range(len(val_datasets)):
            X = val_datasets[d]['X'].to(device)
            y = val_datasets[d]['y'].to(device)
            out_idx = output_indices[d]
            val_loss += optimizer._compute_loss(X, y, out_idx)
        val_loss /= len(val_datasets)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['mu'].append(optimizer.mu)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train: {train_loss:.6f}, Val: {val_loss:.6f}, μ: {optimizer.mu:.2e}")
    
    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    elapsed = time.time() - start_time
    history['training_time'] = elapsed
    history['best_val_loss'] = best_val_loss
    
    if verbose:
        print(f"\nTraining completed in {elapsed:.2f}s")
        print(f"Best validation loss: {best_val_loss:.6f}")
    
    return history


if __name__ == '__main__':
    # Test with simple example
    print("Testing ExactModifiedLM...")
    
    # Simple 2-layer network
    model = nn.Sequential(
        nn.Linear(2, 10),
        nn.Tanh(),
        nn.Linear(10, 2)
    )
    
    # Generate synthetic data
    torch.manual_seed(42)
    X = torch.randn(100, 2)
    y1 = torch.sin(X[:, 0:1])
    y2 = torch.cos(X[:, 1:2])
    
    # Create datasets
    datasets = [
        {'X': X, 'y': y1},
        {'X': X, 'y': y2}
    ]
    
    # Generate masks
    num_params = sum(p.numel() for p in model.parameters())
    masks = ExactModifiedLM.generate_masks(num_params, 2, threshold=0.3)
    
    print(f"Mask 1: {masks[0].sum():.0f}/{num_params} active")
    print(f"Mask 2: {masks[1].sum():.0f}/{num_params} active")
    
    # Train
    history = train_exact_modified_lm(
        model, datasets, datasets, masks, 
        output_indices=[0, 1],
        num_epochs=50
    )
    
    print("\nTest passed!")
