"""
Federated learning client implementations.

Each client maintains:
- Local data partition
- Local model copy
- Training logic specific to the FL algorithm
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from typing import Dict, Optional, Tuple
import copy
from utils import get_model_params, set_model_params, subtract_params


class BaseClient:
    """Base federated learning client."""
    
    def __init__(self, client_id: int, model: nn.Module, dataset, indices,
                 batch_size: int = 32, learning_rate: float = 0.001, device: str = 'cpu'):
        """
        Args:
            client_id: Unique client identifier
            model: Neural network model
            dataset: Full dataset
            indices: Indices of data samples belonging to this client
            batch_size: Local training batch size
            learning_rate: Local learning rate
            device: Device for training
        """
        self.client_id = client_id
        self.model = copy.deepcopy(model).to(device)
        self.device = device
        self.learning_rate = learning_rate
        
        # Create local dataset
        self.local_dataset = Subset(dataset, indices)
        self.num_samples = len(self.local_dataset)
        self.dataloader = DataLoader(self.local_dataset, batch_size=batch_size, 
                                    shuffle=True, drop_last=False)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
    def set_parameters(self, params: Dict[str, torch.Tensor]):
        """Update local model with global parameters."""
        set_model_params(self.model, params)
        
    def get_parameters(self) -> Dict[str, torch.Tensor]:
        """Return current local model parameters."""
        return get_model_params(self.model)
    
    def train(self, epochs: int) -> Dict:
        """
        Local training for specified epochs.
        
        Args:
            epochs: Number of local epochs
            
        Returns:
            Training statistics
        """
        raise NotImplementedError("Subclasses must implement train()")


class FedAvgClient(BaseClient):
    """Client for FedAvg algorithm."""
    
    def train(self, epochs: int) -> Dict:
        """
        Standard local training for FedAvg.
        
        Args:
            epochs: Number of local epochs (E)
            
        Returns:
            dict with 'num_samples' and 'loss'
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in self.dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            total_loss += epoch_loss / len(self.dataloader)
        
        avg_loss = total_loss / epochs
        
        return {
            'num_samples': self.num_samples,
            'loss': avg_loss
        }


class FedProxClient(BaseClient):
    """Client for FedProx algorithm with proximal term."""
    
    def __init__(self, client_id: int, model: nn.Module, dataset, indices,
                 batch_size: int = 32, learning_rate: float = 0.001, 
                 mu: float = 0.01, device: str = 'cpu'):
        """
        Args:
            mu: Proximal term coefficient (μ in the paper)
        """
        super().__init__(client_id, model, dataset, indices, batch_size, learning_rate, device)
        self.mu = mu
        self.global_params = None
        
    def set_parameters(self, params: Dict[str, torch.Tensor]):
        """Update local model and store global parameters for proximal term."""
        super().set_parameters(params)
        # Store global parameters for proximal regularization
        self.global_params = copy.deepcopy(params)
    
    def train(self, epochs: int) -> Dict:
        """
        Local training with proximal term.
        
        Loss = MSE + (μ/2) * ||w - w_global||^2
        
        Args:
            epochs: Number of local epochs
            
        Returns:
            dict with 'num_samples' and 'loss'
        """
        self.model.train()
        total_loss = 0.0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in self.dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x)
                
                # Standard loss
                mse_loss = self.criterion(predictions, batch_y)
                
                # Proximal term: (μ/2) * ||w - w_global||^2
                proximal_loss = 0.0
                for name, param in self.model.named_parameters():
                    proximal_loss += torch.sum((param - self.global_params[name]) ** 2)
                proximal_loss = (self.mu / 2) * proximal_loss
                
                # Total loss
                loss = mse_loss + proximal_loss
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += mse_loss.item()  # Track MSE only for reporting
            
            total_loss += epoch_loss / len(self.dataloader)
        
        avg_loss = total_loss / epochs
        
        return {
            'num_samples': self.num_samples,
            'loss': avg_loss
        }


class SCAFFOLDClient(BaseClient):
    """Client for SCAFFOLD algorithm with control variates."""
    
    def __init__(self, client_id: int, model: nn.Module, dataset, indices,
                 batch_size: int = 32, learning_rate: float = 0.001, device: str = 'cpu'):
        super().__init__(client_id, model, dataset, indices, batch_size, learning_rate, device)
        
        # Initialize local control variate c_i
        self.control_variate = {name: torch.zeros_like(param) 
                               for name, param in self.model.named_parameters()}
        
        # Global control variate c (will be set by server)
        self.global_control_variate = None
        
        # Store initial parameters for computing delta
        self.initial_params = None
        
    def set_control_variates(self, global_c: Dict[str, torch.Tensor]):
        """Set global control variate from server."""
        self.global_control_variate = global_c
    
    def train(self, epochs: int) -> Dict:
        """
        SCAFFOLD training with control variates.
        
        Update rule: w_{t+1} = w_t - η * (∇L(w_t) - c_i + c)
        
        Args:
            epochs: Number of local epochs
            
        Returns:
            dict with 'num_samples', 'loss', 'delta_params', 'delta_control'
        """
        self.model.train()
        
        # Store initial parameters
        self.initial_params = get_model_params(self.model)
        
        total_loss = 0.0
        total_steps = 0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in self.dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                loss.backward()
                
                # Apply control variate correction: gradient - c_i + c
                with torch.no_grad():
                    for name, param in self.model.named_parameters():
                        if param.grad is not None:
                            correction = -self.control_variate[name] + self.global_control_variate[name]
                            param.grad += correction
                
                self.optimizer.step()
                
                epoch_loss += loss.item()
                total_steps += 1
            
            total_loss += epoch_loss / len(self.dataloader)
        
        avg_loss = total_loss / epochs
        
        # Compute parameter change
        final_params = get_model_params(self.model)
        delta_params = subtract_params(final_params, self.initial_params)
        
        # Update local control variate: c_i^{new} = c_i - c + (x - y) / (K * η)
        # where x = initial params, y = final params, K = total_steps
        delta_control = {}
        for name in self.control_variate.keys():
            option_1 = self.global_control_variate[name] - self.control_variate[name]
            option_2 = (self.initial_params[name] - final_params[name]) / (total_steps * self.learning_rate)
            delta_control[name] = option_1 + option_2
        
        # Update local control variate
        for name in self.control_variate.keys():
            self.control_variate[name] += delta_control[name]
        
        return {
            'num_samples': self.num_samples,
            'loss': avg_loss,
            'delta_params': delta_params,
            'delta_control': delta_control,
            'num_steps': total_steps
        }


class FedNovaClient(BaseClient):
    """Client for FedNova algorithm with normalized averaging."""
    
    def train(self, epochs: int) -> Dict:
        """
        FedNova training tracking local steps for normalization.
        
        Args:
            epochs: Number of local epochs
            
        Returns:
            dict with 'num_samples', 'loss', 'num_steps', 'delta_params'
        """
        self.model.train()
        
        # Store initial parameters
        initial_params = get_model_params(self.model)
        
        total_loss = 0.0
        num_steps = 0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in self.dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_steps += 1
            
            total_loss += epoch_loss / len(self.dataloader)
        
        avg_loss = total_loss / epochs
        
        # Compute parameter update (delta)
        final_params = get_model_params(self.model)
        delta_params = subtract_params(final_params, initial_params)
        
        return {
            'num_samples': self.num_samples,
            'loss': avg_loss,
            'num_steps': num_steps,
            'delta_params': delta_params
        }


class FedOptClient(BaseClient):
    """Client for FedOpt algorithms (FedAdam, FedYogi, FedAdagrad)."""
    
    def train(self, epochs: int) -> Dict:
        """
        Standard local training for FedOpt.
        Server-side optimizer handles the aggregation differently.
        
        Args:
            epochs: Number of local epochs
            
        Returns:
            dict with 'num_samples', 'loss', 'delta_params'
        """
        self.model.train()
        
        # Store initial parameters
        initial_params = get_model_params(self.model)
        
        total_loss = 0.0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in self.dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            total_loss += epoch_loss / len(self.dataloader)
        
        avg_loss = total_loss / epochs
        
        # Compute parameter update (pseudo-gradient for server optimizer)
        final_params = get_model_params(self.model)
        delta_params = subtract_params(final_params, initial_params)
        
        return {
            'num_samples': self.num_samples,
            'loss': avg_loss,
            'delta_params': delta_params
        }