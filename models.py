"""
Neural Network Models for Energy Forecasting

This module implements:
1. MLP (Multi-Layer Perceptron) - Baseline model
2. KAN (Kolmogorov-Arnold Network) - Explainable model with univariate functions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Set random seed for reproducibility
SEED = 42
torch.manual_seed(SEED)


class MLP(nn.Module):
    """
    Multi-Layer Perceptron baseline model.
    
    Architecture: Input -> Hidden1 -> ReLU -> Hidden2 -> ReLU -> Output
    """
    
    def __init__(self, input_dim=8, hidden_dim=64, output_dim=2):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class ShallowMLP(nn.Module):
    """
    Shallow MLP with single hidden layer for fair comparison with SimpleKAN.
    
    With input_dim=2, hidden_dim=25, output_dim=5:
    Parameters = 2*25 + 25 + 25*5 + 5 = 205 (same as SimpleKAN)
    
    Architecture: Input -> Hidden -> ReLU -> Output
    """
    
    def __init__(self, input_dim=2, hidden_dim=25, output_dim=5):
        super(ShallowMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
        # Store for reference
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class BSplineBasis(nn.Module):
    """
    B-spline basis functions for KAN univariate transformations.
    
    This creates learnable univariate functions using B-spline approximation.
    """
    
    def __init__(self, num_knots=10, degree=3):
        super(BSplineBasis, self).__init__()
        self.num_knots = num_knots
        self.degree = degree
        self.num_basis = num_knots + degree - 1
        
        # Learnable coefficients for B-spline basis
        self.coefficients = nn.Parameter(torch.randn(self.num_basis) * 0.1)
        
        # Fixed knots (uniformly spaced on [-3, 3] to cover normalized data)
        knots = torch.linspace(-3, 3, num_knots)
        # Extend knots for B-spline
        extended_knots = torch.cat([
            knots[0].repeat(degree),
            knots,
            knots[-1].repeat(degree)
        ])
        self.register_buffer('knots', extended_knots)
    
    def _bspline_basis(self, x, i, k):
        """Compute B-spline basis function B_{i,k}(x) using Cox-de Boor recursion."""
        if k == 0:
            return ((self.knots[i] <= x) & (x < self.knots[i + 1])).float()
        else:
            left_num = x - self.knots[i]
            left_den = self.knots[i + k] - self.knots[i]
            left = torch.zeros_like(x) if left_den == 0 else left_num / left_den * self._bspline_basis(x, i, k - 1)
            
            right_num = self.knots[i + k + 1] - x
            right_den = self.knots[i + k + 1] - self.knots[i + 1]
            right = torch.zeros_like(x) if right_den == 0 else right_num / right_den * self._bspline_basis(x, i + 1, k - 1)
            
            return left + right
    
    def forward(self, x):
        """Compute the B-spline function value at x."""
        # x shape: (batch_size,)
        result = torch.zeros_like(x)
        for i in range(self.num_basis):
            basis = self._bspline_basis(x, i, self.degree)
            result = result + self.coefficients[i] * basis
        return result
    
    def get_function_values(self, x_range=(-3, 3), num_points=100):
        """Get function values for visualization."""
        x = torch.linspace(x_range[0], x_range[1], num_points)
        with torch.no_grad():
            y = self.forward(x)
        return x.numpy(), y.numpy()


class SimpleBSpline(nn.Module):
    """
    Simplified B-spline using learnable piece-wise linear + smooth functions.
    More numerically stable than full B-spline recursion.
    """
    
    def __init__(self, num_basis=20, grid_range=(-3, 3)):
        super(SimpleBSpline, self).__init__()
        self.num_basis = num_basis
        
        # Grid points
        grid = torch.linspace(grid_range[0], grid_range[1], num_basis)
        self.register_buffer('grid', grid)
        
        # Learnable coefficients
        self.coefficients = nn.Parameter(torch.zeros(num_basis))
        
        # Scale parameter
        step = (grid_range[1] - grid_range[0]) / (num_basis - 1)
        self.register_buffer('scale', torch.tensor(1.0 / step))
    
    def forward(self, x):
        """
        Compute function value using RBF-like interpolation.
        """
        # x shape: (batch_size,)
        # Compute distances to grid points
        diff = x.unsqueeze(-1) - self.grid  # (batch_size, num_basis)
        
        # RBF kernel (Gaussian-like, but using quadratic for smoothness)
        weights = torch.exp(-0.5 * (diff * self.scale) ** 2)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Weighted sum
        result = (weights * self.coefficients).sum(dim=-1)
        return result
    
    def get_function_values(self, x_range=(-3, 3), num_points=100):
        """Get function values for visualization."""
        x = torch.linspace(x_range[0], x_range[1], num_points)
        if next(self.parameters()).is_cuda:
            x = x.cuda()
        with torch.no_grad():
            y = self.forward(x)
        return x.cpu().numpy(), y.cpu().numpy()


class KANLayer(nn.Module):
    """
    Kolmogorov-Arnold Network Layer.
    
    Implements: sum_{i} g_i(x_i) where g_i are learnable univariate functions.
    """
    
    def __init__(self, input_dim, output_dim, num_basis=20):
        super(KANLayer, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Univariate functions for each input-output pair
        self.univariate_funcs = nn.ModuleList([
            nn.ModuleList([
                SimpleBSpline(num_basis=num_basis) for _ in range(input_dim)
            ]) for _ in range(output_dim)
        ])
        
        # Bias for each output
        self.bias = nn.Parameter(torch.zeros(output_dim))
    
    def forward(self, x):
        """
        Forward pass through KAN layer.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        batch_size = x.shape[0]
        outputs = []
        
        for j in range(self.output_dim):
            out_j = torch.zeros(batch_size, device=x.device)
            for i in range(self.input_dim):
                out_j = out_j + self.univariate_funcs[j][i](x[:, i])
            out_j = out_j + self.bias[j]
            outputs.append(out_j)
        
        return torch.stack(outputs, dim=1)
    
    def get_univariate_functions(self, input_idx, output_idx=0):
        """Get the univariate function for visualization."""
        return self.univariate_funcs[output_idx][input_idx]


class KAN(nn.Module):
    """
    Kolmogorov-Arnold Network for explainable regression.
    
    Architecture based on Kolmogorov representation theorem:
    f(x1, ..., xn) = sum_{q} Phi_q(sum_{p} phi_{q,p}(x_p))
    
    Simplified to: sum_{i} g_i(x_i) with learnable g_i functions.
    """
    
    def __init__(self, input_dim=8, hidden_dim=32, output_dim=2, num_basis=20):
        super(KAN, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # KAN layers
        self.layer1 = KANLayer(input_dim, hidden_dim, num_basis=num_basis)
        self.layer2 = KANLayer(hidden_dim, output_dim, num_basis=num_basis)
        
        # Store for interpretability
        self.hidden_dim = hidden_dim
        self.num_basis = num_basis
    
    def forward(self, x):
        """Forward pass through KAN."""
        h = self.layer1(x)
        h = torch.tanh(h)  # Activation between layers
        out = self.layer2(h)
        return out
    
    def get_input_functions(self):
        """
        Get the first layer univariate functions for interpretability.
        These show how each input feature contributes to the prediction.
        """
        return self.layer1.univariate_funcs


class SimpleKAN(nn.Module):
    """
    Single-layer KAN for maximum interpretability.
    
    Directly maps: y = sum_{i} g_i(x_i) + bias
    """
    
    def __init__(self, input_dim=8, output_dim=2, num_basis=20):
        super(SimpleKAN, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Single KAN layer
        self.layer = KANLayer(input_dim, output_dim, num_basis=num_basis)
    
    def forward(self, x):
        """Forward pass."""
        return self.layer(x)
    
    def get_univariate_function(self, input_idx, output_idx=0):
        """Get univariate function g_i for feature i."""
        return self.layer.get_univariate_functions(input_idx, output_idx)
    
    def visualize_functions(self, feature_names=None, x_range=(-3, 3), num_points=100):
        """
        Get all univariate function values for visualization.
        
        Returns:
            Dictionary mapping feature index to (x, y) arrays for each output
        """
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(self.input_dim)]
        
        results = {}
        for out_idx in range(self.output_dim):
            results[out_idx] = {}
            for in_idx in range(self.input_dim):
                func = self.get_univariate_function(in_idx, out_idx)
                x, y = func.get_function_values(x_range, num_points)
                results[out_idx][feature_names[in_idx]] = (x, y)
        
        return results


def count_parameters(model):
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test models
    print("Testing MLP...")
    mlp = MLP(input_dim=8, hidden_dim=64, output_dim=2)
    x = torch.randn(32, 8)
    y = mlp(x)
    print(f"MLP output shape: {y.shape}")
    print(f"MLP parameters: {count_parameters(mlp)}")
    
    print("\nTesting KAN...")
    kan = KAN(input_dim=8, hidden_dim=32, output_dim=2, num_basis=20)
    y = kan(x)
    print(f"KAN output shape: {y.shape}")
    print(f"KAN parameters: {count_parameters(kan)}")
    
    print("\nTesting SimpleKAN...")
    simple_kan = SimpleKAN(input_dim=8, output_dim=2, num_basis=20)
    y = simple_kan(x)
    print(f"SimpleKAN output shape: {y.shape}")
    print(f"SimpleKAN parameters: {count_parameters(simple_kan)}")
    
    # Test visualization
    print("\nTesting function visualization...")
    funcs = simple_kan.visualize_functions()
    print(f"Number of outputs: {len(funcs)}")
    print(f"Features per output: {len(funcs[0])}")
