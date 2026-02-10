"""
Neural network models for traffic prediction.

Architecture: LSTM-based temporal model
- Input: (batch, seq_len, num_nodes, num_features)
- Output: (batch, pred_horizon, num_nodes, num_features)
"""

import torch
import torch.nn as nn


class TrafficLSTM(nn.Module):
    """LSTM model for traffic prediction."""
    
    def __init__(self, num_nodes: int, num_features: int, hidden_dim: int = 64,
                 num_layers: int = 2, pred_horizon: int = 3, dropout: float = 0.1):
        """
        Args:
            num_nodes: Number of traffic nodes/sensors
            num_features: Number of features per node (e.g., speed, flow, occupancy)
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            pred_horizon: Number of future timesteps to predict
            dropout: Dropout rate
        """
        super(TrafficLSTM, self).__init__()
        
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pred_horizon = pred_horizon
        
        # Process each node's features through LSTM
        # Input per node: (batch, seq_len, num_features)
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Decoder to generate predictions
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_features * pred_horizon)
        )
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch, seq_len, num_nodes, num_features)
            
        Returns:
            predictions: Tensor of shape (batch, pred_horizon, num_nodes, num_features)
        """
        batch_size, seq_len, num_nodes, num_features = x.shape
        
        # Process each node independently
        # Reshape: (batch * num_nodes, seq_len, num_features)
        x_reshaped = x.permute(0, 2, 1, 3).reshape(batch_size * num_nodes, seq_len, num_features)
        
        # LSTM forward pass
        # lstm_out: (batch * num_nodes, seq_len, hidden_dim)
        lstm_out, (h_n, c_n) = self.lstm(x_reshaped)
        
        # Use final hidden state for prediction
        # h_n[-1]: (batch * num_nodes, hidden_dim)
        final_hidden = h_n[-1]
        
        # Decode to predictions
        # out: (batch * num_nodes, num_features * pred_horizon)
        out = self.decoder(final_hidden)
        
        # Reshape to (batch, num_nodes, pred_horizon, num_features)
        out = out.reshape(batch_size, num_nodes, self.pred_horizon, num_features)
        
        # Permute to (batch, pred_horizon, num_nodes, num_features)
        predictions = out.permute(0, 2, 1, 3)
        
        return predictions


class TrafficGRU(nn.Module):
    """GRU model for traffic prediction (alternative to LSTM)."""
    
    def __init__(self, num_nodes: int, num_features: int, hidden_dim: int = 64,
                 num_layers: int = 2, pred_horizon: int = 3, dropout: float = 0.1):
        super(TrafficGRU, self).__init__()
        
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pred_horizon = pred_horizon
        
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_features * pred_horizon)
        )
        
    def forward(self, x):
        batch_size, seq_len, num_nodes, num_features = x.shape
        
        x_reshaped = x.permute(0, 2, 1, 3).reshape(batch_size * num_nodes, seq_len, num_features)
        
        gru_out, h_n = self.gru(x_reshaped)
        final_hidden = h_n[-1]
        
        out = self.decoder(final_hidden)
        out = out.reshape(batch_size, num_nodes, self.pred_horizon, num_features)
        predictions = out.permute(0, 2, 1, 3)
        
        return predictions