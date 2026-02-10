"""
Dataset loaders for federated traffic prediction.

Assumptions:
- SUMO synthetic data: CSV format with columns [timestamp, node_id, speed, flow, occupancy]
- METR-LA: Preprocessed HDF5 with shape (num_samples, num_nodes, num_features)
- PEMS-BAY: Preprocessed HDF5 with shape (num_samples, num_nodes, num_features)

All datasets should have:
- train/val/test splits already defined
- Normalized values (or normalization parameters provided)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import pandas as pd
from typing import Tuple, List, Optional


class TrafficDataset(Dataset):
    """Base class for traffic prediction datasets."""
    
    def __init__(self, data: np.ndarray, seq_len: int, pred_horizon: int):
        """
        Args:
            data: Array of shape (num_samples, num_nodes, num_features)
            seq_len: Length of input sequence
            pred_horizon: Number of steps to predict
        """
        self.data = data
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon
        
    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_horizon + 1
    
    def __getitem__(self, idx):
        # Input: historical sequence
        x = self.data[idx:idx + self.seq_len]
        # Target: future values
        y = self.data[idx + self.seq_len:idx + self.seq_len + self.pred_horizon]
        
        return torch.FloatTensor(x), torch.FloatTensor(y)

class SUMODatasetLoader:
    """FIXED: Loader for SUMO synthetic traffic data."""
    
    def __init__(self, data_path: str, seq_len: int = 12, pred_horizon: int = 3):
        """
        Args:
            data_path: Path to SUMO CSV file (with timestamp, node_id, Speed, etc.)
            seq_len: Historical window size
            pred_horizon: Prediction horizon
        
        Expected CSV format:
            timestamp, node_id, Speed, Acceleration, gap
        """
        self.data_path = data_path
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon
        
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
            train_data, val_data, test_data
            Each with shape (num_samples, num_nodes, num_features)
        """
        df = pd.read_csv(self.data_path)
        
        # Get unique timestamps and nodes
        timestamps = sorted(df['timestamp'].unique())
        nodes = sorted(df['node_id'].unique())
        
        num_nodes = len(nodes)
        num_timestamps = len(timestamps)
        
        # Determine features (all columns except timestamp and node_id)
        feature_cols = [col for col in df.columns if col not in ['timestamp', 'node_id']]
        num_features = len(feature_cols)
        
        print(f"   Building tensor: {num_timestamps} timestamps × {num_nodes} nodes × {num_features} features")
        
        # Create node_id to index mapping
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        
        # Initialize data array
        data = np.zeros((num_timestamps, num_nodes, num_features))
        
        # Fill data array
        for _, row in df.iterrows():
            t_idx = timestamps.index(row['timestamp'])
            n_idx = node_to_idx[row['node_id']]
            
            for f_idx, feature in enumerate(feature_cols):
                data[t_idx, n_idx, f_idx] = row[feature]
        
        # Handle missing values (vehicles might not exist at all timesteps)
        # Forward fill missing values per node
        for n in range(num_nodes):
            for f in range(num_features):
                node_feature_data = data[:, n, f]
                # Replace 0s that are actually missing with forward fill
                mask = node_feature_data == 0
                if mask.any():
                    # Simple forward fill
                    for i in range(1, len(node_feature_data)):
                        if mask[i] and not mask[i-1]:
                            data[i, n, f] = data[i-1, n, f]
        
        # Split: 70% train, 15% val, 15% test
        train_size = int(0.7 * num_timestamps)
        val_size = int(0.15 * num_timestamps)
        
        train_data = data[:train_size]
        val_data = data[train_size:train_size + val_size]
        test_data = data[train_size + val_size:]
        
        return train_data, val_data, test_data
    
    def create_datasets(self) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
        train_data, val_data, test_data = self.load_data()
        
        train_dataset = TrafficDataset(train_data, self.seq_len, self.pred_horizon)
        val_dataset = TrafficDataset(val_data, self.seq_len, self.pred_horizon)
        test_dataset = TrafficDataset(test_data, self.seq_len, self.pred_horizon)
        
        return train_dataset, val_dataset, test_dataset

class METRLADatasetLoader:
    """Loader for METR-LA traffic dataset."""
    
    def __init__(self, data_path: str, seq_len: int = 12, pred_horizon: int = 3):
        """
        Args:
            data_path: Path to HDF5 file containing preprocessed METR-LA data
            
        Expected HDF5 structure:
            /train: (num_train_samples, num_nodes, num_features)
            /val: (num_val_samples, num_nodes, num_features)
            /test: (num_test_samples, num_nodes, num_features)
        """
        self.data_path = data_path
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon
        
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        with h5py.File(self.data_path, 'r') as f:
            train_data = f['train'][:]
            val_data = f['val'][:]
            test_data = f['test'][:]
        
        return train_data, val_data, test_data
    
    def create_datasets(self) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
        train_data, val_data, test_data = self.load_data()
        
        train_dataset = TrafficDataset(train_data, self.seq_len, self.pred_horizon)
        val_dataset = TrafficDataset(val_data, self.seq_len, self.pred_horizon)
        test_dataset = TrafficDataset(test_data, self.seq_len, self.pred_horizon)
        
        return train_dataset, val_dataset, test_dataset


class PEMSBAYDatasetLoader:
    """Loader for PEMS-BAY traffic dataset."""
    
    def __init__(self, data_path: str, seq_len: int = 12, pred_horizon: int = 3):
        """
        Args:
            data_path: Path to HDF5 file containing preprocessed PEMS-BAY data
            
        Expected HDF5 structure:
            /train: (num_train_samples, num_nodes, num_features)
            /val: (num_val_samples, num_nodes, num_features)
            /test: (num_test_samples, num_nodes, num_features)
        """
        self.data_path = data_path
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon
        
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        with h5py.File(self.data_path, 'r') as f:
            train_data = f['train'][:]
            val_data = f['val'][:]
            test_data = f['test'][:]
        
        return train_data, val_data, test_data
    
    def create_datasets(self) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
        train_data, val_data, test_data = self.load_data()
        
        train_dataset = TrafficDataset(train_data, self.seq_len, self.pred_horizon)
        val_dataset = TrafficDataset(val_data, self.seq_len, self.pred_horizon)
        test_dataset = TrafficDataset(test_data, self.seq_len, self.pred_horizon)
        
        return train_dataset, val_dataset, test_dataset


def partition_data_iid(dataset: TrafficDataset, num_clients: int) -> List[List[int]]:
    """
    Partition dataset indices into IID subsets for federated clients.
    
    Args:
        dataset: Traffic dataset
        num_clients: Number of federated clients
        
    Returns:
        List of index lists, one per client
    """
    num_samples = len(dataset)
    indices = np.random.permutation(num_samples)
    
    # Divide indices evenly among clients
    client_indices = np.array_split(indices, num_clients)
    
    return [idx.tolist() for idx in client_indices]


def partition_data_non_iid(dataset: TrafficDataset, num_clients: int, 
                           concentration: float = 0.5) -> List[List[int]]:
    """
    Partition dataset into non-IID subsets using Dirichlet distribution.
    
    Args:
        dataset: Traffic dataset
        num_clients: Number of federated clients
        concentration: Dirichlet concentration parameter (lower = more non-IID)
        
    Returns:
        List of index lists, one per client
    """
    num_samples = len(dataset)
    indices = np.random.permutation(num_samples)
    
    # Use Dirichlet to determine proportion of data each client gets
    proportions = np.random.dirichlet([concentration] * num_clients)
    proportions = (proportions * num_samples).astype(int)
    
    # Adjust last client to get exactly num_samples total
    proportions[-1] = num_samples - proportions[:-1].sum()
    
    # Split indices according to proportions
    client_indices = []
    start_idx = 0
    for prop in proportions:
        end_idx = start_idx + prop
        client_indices.append(indices[start_idx:end_idx].tolist())
        start_idx = end_idx
    
    return client_indices