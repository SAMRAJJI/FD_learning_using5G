"""Utility functions and evaluation metrics."""

import torch
import numpy as np
from typing import Dict
import copy


def compute_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """
    Compute MAE and RMSE metrics.
    
    Args:
        predictions: Predicted values (batch, pred_horizon, num_nodes, num_features)
        targets: Ground truth values (same shape)
        
    Returns:
        Dictionary with 'mae' and 'rmse' keys
    """
    mae = torch.mean(torch.abs(predictions - targets)).item()
    rmse = torch.sqrt(torch.mean((predictions - targets) ** 2)).item()
    
    return {'mae': mae, 'rmse': rmse}


def get_model_params(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Extract model parameters as a dictionary."""
    return {name: param.data.clone() for name, param in model.named_parameters()}


def set_model_params(model: torch.nn.Module, params: Dict[str, torch.Tensor]):
    """Set model parameters from a dictionary."""
    model_dict = model.state_dict()
    model_dict.update(params)
    model.load_state_dict(model_dict)


def subtract_params(params1: Dict[str, torch.Tensor], 
                   params2: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Subtract params2 from params1."""
    return {key: params1[key] - params2[key] for key in params1.keys()}


def add_params(params1: Dict[str, torch.Tensor], 
              params2: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Add params2 to params1."""
    return {key: params1[key] + params2[key] for key in params1.keys()}


def scale_params(params: Dict[str, torch.Tensor], 
                scale: float) -> Dict[str, torch.Tensor]:
    """Scale parameters by a scalar."""
    return {key: params[key] * scale for key in params.keys()}


def zero_params_like(params: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Create zero parameters with same structure."""
    return {key: torch.zeros_like(params[key]) for key in params.keys()}