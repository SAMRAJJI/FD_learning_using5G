"""
Federated learning server implementations.

Each server handles:
- Global model aggregation
- Algorithm-specific update logic
- Communication with clients
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple
import copy
from utils import (get_model_params, set_model_params, subtract_params, 
                   add_params, scale_params, zero_params_like)


class BaseServer:
    """Base federated learning server."""
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Args:
            model: Global neural network model
            device: Device for computation
        """
        self.global_model = model.to(device)
        self.device = device
        
    def get_global_parameters(self) -> Dict[str, torch.Tensor]:
        """Return global model parameters."""
        return get_model_params(self.global_model)
    
    def set_global_parameters(self, params: Dict[str, torch.Tensor]):
        """Update global model parameters."""
        set_model_params(self.global_model, params)
    
    def aggregate(self, client_updates: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Aggregate client updates to update global model.
        
        Args:
            client_updates: List of dicts from client training
            
        Returns:
            Updated global parameters
        """
        raise NotImplementedError("Subclasses must implement aggregate()")


class FedAvgServer(BaseServer):
    """Server for FedAvg algorithm."""
    
    def aggregate(self, client_updates: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        FedAvg aggregation: weighted average by number of samples.
        
        w_global = Σ(n_k / n_total) * w_k
        
        Args:
            client_updates: List of dicts with keys 'num_samples' and model params
            
        Returns:
            Aggregated global parameters
        """
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        # Initialize aggregated parameters
        aggregated_params = None
        
        for update in client_updates:
            client_params = update['params']
            weight = update['num_samples'] / total_samples
            
            # Scale client parameters by weight
            weighted_params = scale_params(client_params, weight)
            
            if aggregated_params is None:
                aggregated_params = weighted_params
            else:
                aggregated_params = add_params(aggregated_params, weighted_params)
        
        # Update global model
        self.set_global_parameters(aggregated_params)
        
        return aggregated_params


class FedProxServer(BaseServer):
    """Server for FedProx algorithm."""
    
    def aggregate(self, client_updates: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        FedProx uses same aggregation as FedAvg.
        The proximal term is handled on client side.
        
        Args:
            client_updates: List of dicts with keys 'num_samples' and model params
            
        Returns:
            Aggregated global parameters
        """
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        aggregated_params = None
        
        for update in client_updates:
            client_params = update['params']
            weight = update['num_samples'] / total_samples
            weighted_params = scale_params(client_params, weight)
            
            if aggregated_params is None:
                aggregated_params = weighted_params
            else:
                aggregated_params = add_params(aggregated_params, weighted_params)
        
        self.set_global_parameters(aggregated_params)
        
        return aggregated_params


class SCAFFOLDServer(BaseServer):
    """Server for SCAFFOLD algorithm with control variates."""
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        super().__init__(model, device)
        
        # Initialize global control variate c
        self.global_control_variate = {
            name: torch.zeros_like(param) 
            for name, param in self.global_model.named_parameters()
        }
    
    def get_global_control_variate(self) -> Dict[str, torch.Tensor]:
        """Return global control variate."""
        return self.global_control_variate
    
    def aggregate(self, client_updates: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        SCAFFOLD aggregation with control variate updates.
        
        x_{t+1} = x_t + (1/M) * Σ Δx_i
        c_{t+1} = c_t + (1/M) * Σ Δc_i
        
        Args:
            client_updates: List of dicts with 'num_samples', 'delta_params', 'delta_control'
            
        Returns:
            Updated global parameters
        """
        num_clients = len(client_updates)
        
        # Aggregate parameter updates
        aggregated_delta = None
        for update in client_updates:
            delta_params = update['delta_params']
            
            if aggregated_delta is None:
                aggregated_delta = scale_params(delta_params, 1.0 / num_clients)
            else:
                aggregated_delta = add_params(
                    aggregated_delta, 
                    scale_params(delta_params, 1.0 / num_clients)
                )
        
        # Update global parameters: x = x + Δx
        current_params = self.get_global_parameters()
        new_params = add_params(current_params, aggregated_delta)
        self.set_global_parameters(new_params)
        
        # Aggregate control variate updates
        aggregated_control_delta = None
        for update in client_updates:
            delta_control = update['delta_control']
            
            if aggregated_control_delta is None:
                aggregated_control_delta = scale_params(delta_control, 1.0 / num_clients)
            else:
                aggregated_control_delta = add_params(
                    aggregated_control_delta,
                    scale_params(delta_control, 1.0 / num_clients)
                )
        
        # Update global control variate: c = c + Δc
        self.global_control_variate = add_params(
            self.global_control_variate, 
            aggregated_control_delta
        )
        
        return new_params


class FedNovaServer(BaseServer):
    """Server for FedNova algorithm with normalized averaging."""
    
    def aggregate(self, client_updates: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        FedNova aggregation with step normalization.
        
        Δw_global = Σ(n_k / n_total) * (τ_effective / τ_k) * Δw_k
        
        where τ_k is the number of local steps for client k
        and τ_effective is a normalization factor
        
        Args:
            client_updates: List of dicts with 'num_samples', 'num_steps', 'delta_params'
            
        Returns:
            Updated global parameters
        """
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        # Compute effective tau (using weighted average of local steps)
        tau_effective = sum(
            (update['num_samples'] / total_samples) * update['num_steps']
            for update in client_updates
        )
        
        # Aggregate normalized updates
        aggregated_delta = None
        
        for update in client_updates:
            delta_params = update['delta_params']
            n_k = update['num_samples']
            tau_k = update['num_steps']
            
            # Weight = (n_k / n_total) * (tau_effective / tau_k)
            weight = (n_k / total_samples) * (tau_effective / tau_k)
            
            weighted_delta = scale_params(delta_params, weight)
            
            if aggregated_delta is None:
                aggregated_delta = weighted_delta
            else:
                aggregated_delta = add_params(aggregated_delta, weighted_delta)
        
        # Update global model: w = w + Δw
        current_params = self.get_global_parameters()
        new_params = add_params(current_params, aggregated_delta)
        self.set_global_parameters(new_params)
        
        return new_params


class FedOptServer(BaseServer):
    """Server for FedOpt algorithms with server-side optimization."""
    
    def __init__(self, model: nn.Module, optimizer_name: str = 'adam',
                 server_lr: float = 1.0, beta1: float = 0.9, beta2: float = 0.99,
                 tau: float = 1e-3, device: str = 'cpu'):
        """
        Args:
            optimizer_name: 'adam', 'yogi', or 'adagrad'
            server_lr: Server learning rate (η)
            beta1: First moment decay (β1)
            beta2: Second moment decay (β2)
            tau: Epsilon for numerical stability (τ)
        """
        super().__init__(model, device)
        
        self.optimizer_name = optimizer_name.lower()
        self.server_lr = server_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.tau = tau
        
        # Initialize optimizer state
        # m_t: first moment estimate
        # v_t: second moment estimate
        self.m = zero_params_like(self.get_global_parameters())
        self.v = zero_params_like(self.get_global_parameters())
        
        # Time step for bias correction
        self.t = 0
    
    def aggregate(self, client_updates: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        FedOpt aggregation with server-side adaptive optimization.
        
        1. Compute pseudo-gradient: Δ = Σ(n_k / n_total) * Δw_k
        2. Update moments based on optimizer type
        3. Apply update: w = w - η * m_t / (√v_t + τ)
        
        Args:
            client_updates: List of dicts with 'num_samples', 'delta_params'
            
        Returns:
            Updated global parameters
        """
        self.t += 1
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        # Compute weighted pseudo-gradient (aggregated delta)
        pseudo_gradient = None
        for update in client_updates:
            delta_params = update['delta_params']
            weight = update['num_samples'] / total_samples
            weighted_delta = scale_params(delta_params, weight)
            
            if pseudo_gradient is None:
                pseudo_gradient = weighted_delta
            else:
                pseudo_gradient = add_params(pseudo_gradient, weighted_delta)
        
        # Update first moment: m_t = β1 * m_{t-1} + (1 - β1) * Δ
        self.m = add_params(
            scale_params(self.m, self.beta1),
            scale_params(pseudo_gradient, 1 - self.beta1)
        )
        
        # Update second moment based on optimizer type
        if self.optimizer_name == 'adam':
            # FedAdam: v_t = β2 * v_{t-1} + (1 - β2) * Δ^2
            delta_squared = {k: v ** 2 for k, v in pseudo_gradient.items()}
            self.v = add_params(
                scale_params(self.v, self.beta2),
                scale_params(delta_squared, 1 - self.beta2)
            )
            
        elif self.optimizer_name == 'yogi':
            # FedYogi: v_t = v_{t-1} - (1 - β2) * sign(v_{t-1} - Δ^2) * Δ^2
            delta_squared = {k: v ** 2 for k, v in pseudo_gradient.items()}
            for key in self.v.keys():
                sign = torch.sign(self.v[key] - delta_squared[key])
                self.v[key] = self.v[key] - (1 - self.beta2) * sign * delta_squared[key]
                
        elif self.optimizer_name == 'adagrad':
            # FedAdagrad: v_t = v_{t-1} + Δ^2 (no decay)
            delta_squared = {k: v ** 2 for k, v in pseudo_gradient.items()}
            self.v = add_params(self.v, delta_squared)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_name}")
        
        # Bias correction for Adam and Yogi
        if self.optimizer_name in ['adam', 'yogi']:
            m_hat = scale_params(self.m, 1.0 / (1 - self.beta1 ** self.t))
            v_hat = scale_params(self.v, 1.0 / (1 - self.beta2 ** self.t))
        else:
            m_hat = self.m
            v_hat = self.v
        
        # Compute parameter update: Δw = η * m_hat / (√v_hat + τ)
        update = {}
        for key in m_hat.keys():
            update[key] = self.server_lr * m_hat[key] / (torch.sqrt(v_hat[key]) + self.tau)
        
        # Apply update: w = w + Δw (note: delta already represents desired change direction)
        current_params = self.get_global_parameters()
        new_params = add_params(current_params, update)
        self.set_global_parameters(new_params)
        
        return new_params