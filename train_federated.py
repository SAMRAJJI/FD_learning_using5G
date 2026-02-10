"""
Main training script for federated learning experiments.

Supports all algorithms: FedAvg, FedProx, SCAFFOLD, FedNova, FedOpt variants
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import argparse
from typing import Dict, List
import json
import os
from pathlib import Path

from datasets import (SUMODatasetLoader, METRLADatasetLoader, PEMSBAYDatasetLoader,
                     partition_data_iid, partition_data_non_iid)
from models import TrafficLSTM, TrafficGRU
from client import (FedAvgClient, FedProxClient, SCAFFOLDClient, 
                   FedNovaClient, FedOptClient)
from server import (FedAvgServer, FedProxServer, SCAFFOLDServer, 
                   FedNovaServer, FedOptServer)
from utils import compute_metrics


def evaluate_model(model: nn.Module, test_loader: DataLoader, 
                   device: str) -> Dict[str, float]:
    """
    Evaluate model on test set.
    
    Args:
        model: Neural network model
        test_loader: Test data loader
        device: Device for computation
        
    Returns:
        Dictionary with MAE and RMSE
    """
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            predictions = model(batch_x)
            
            all_predictions.append(predictions.cpu())
            all_targets.append(batch_y.cpu())
    
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    metrics = compute_metrics(all_predictions, all_targets)
    
    return metrics


def run_fedavg(args, clients: List[FedAvgClient], server: FedAvgServer,
               test_loader: DataLoader) -> Dict:
    """Run FedAvg training."""
    
    print(f"\n{'='*50}")
    print(f"Running FedAvg")
    print(f"{'='*50}\n")
    
    results = {'rounds': [], 'mae': [], 'rmse': [], 'train_loss': []}
    
    for round_idx in range(args.num_rounds):
        print(f"Round {round_idx + 1}/{args.num_rounds}")
        
        # Sample clients
        num_selected = max(1, int(args.client_fraction * len(clients)))
        selected_indices = np.random.choice(len(clients), num_selected, replace=False)
        selected_clients = [clients[i] for i in selected_indices]
        
        # Distribute global model to clients
        global_params = server.get_global_parameters()
        for client in selected_clients:
            client.set_parameters(global_params)
        
        # Local training
        client_updates = []
        total_loss = 0.0
        for client in selected_clients:
            update = client.train(epochs=args.local_epochs)
            update['params'] = client.get_parameters()
            client_updates.append(update)
            total_loss += update['loss']
        
        avg_train_loss = total_loss / len(selected_clients)
        
        # Server aggregation
        server.aggregate(client_updates)
        
        # Evaluation
        metrics = evaluate_model(server.global_model, test_loader, args.device)
        
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Test MAE: {metrics['mae']:.4f}, Test RMSE: {metrics['rmse']:.4f}")
        
        results['rounds'].append(round_idx + 1)
        results['mae'].append(metrics['mae'])
        results['rmse'].append(metrics['rmse'])
        results['train_loss'].append(avg_train_loss)
    
    return results


def run_fedprox(args, clients: List[FedProxClient], server: FedProxServer,
                test_loader: DataLoader) -> Dict:
    """Run FedProx training."""
    
    print(f"\n{'='*50}")
    print(f"Running FedProx (μ={args.mu})")
    print(f"{'='*50}\n")
    
    results = {'rounds': [], 'mae': [], 'rmse': [], 'train_loss': []}
    
    for round_idx in range(args.num_rounds):
        print(f"Round {round_idx + 1}/{args.num_rounds}")
        
        num_selected = max(1, int(args.client_fraction * len(clients)))
        selected_indices = np.random.choice(len(clients), num_selected, replace=False)
        selected_clients = [clients[i] for i in selected_indices]
        
        global_params = server.get_global_parameters()
        for client in selected_clients:
            client.set_parameters(global_params)
        
        client_updates = []
        total_loss = 0.0
        for client in selected_clients:
            update = client.train(epochs=args.local_epochs)
            update['params'] = client.get_parameters()
            client_updates.append(update)
            total_loss += update['loss']
        
        avg_train_loss = total_loss / len(selected_clients)
        
        server.aggregate(client_updates)
        
        metrics = evaluate_model(server.global_model, test_loader, args.device)
        
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Test MAE: {metrics['mae']:.4f}, Test RMSE: {metrics['rmse']:.4f}")
        
        results['rounds'].append(round_idx + 1)
        results['mae'].append(metrics['mae'])
        results['rmse'].append(metrics['rmse'])
        results['train_loss'].append(avg_train_loss)
    
    return results


def run_scaffold(args, clients: List[SCAFFOLDClient], server: SCAFFOLDServer,
                 test_loader: DataLoader) -> Dict:
    """Run SCAFFOLD training."""
    
    print(f"\n{'='*50}")
    print(f"Running SCAFFOLD")
    print(f"{'='*50}\n")
    
    results = {'rounds': [], 'mae': [], 'rmse': [], 'train_loss': []}
    
    for round_idx in range(args.num_rounds):
        print(f"Round {round_idx + 1}/{args.num_rounds}")
        
        num_selected = max(1, int(args.client_fraction * len(clients)))
        selected_indices = np.random.choice(len(clients), num_selected, replace=False)
        selected_clients = [clients[i] for i in selected_indices]
        
        # Distribute global model and control variate
        global_params = server.get_global_parameters()
        global_control = server.get_global_control_variate()
        
        for client in selected_clients:
            client.set_parameters(global_params)
            client.set_control_variates(global_control)
        
        # Local training
        client_updates = []
        total_loss = 0.0
        for client in selected_clients:
            update = client.train(epochs=args.local_epochs)
            client_updates.append(update)
            total_loss += update['loss']
        
        avg_train_loss = total_loss / len(selected_clients)
        
        # Server aggregation (updates both parameters and control variates)
        server.aggregate(client_updates)
        
        # Evaluation
        metrics = evaluate_model(server.global_model, test_loader, args.device)
        
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Test MAE: {metrics['mae']:.4f}, Test RMSE: {metrics['rmse']:.4f}")
        
        results['rounds'].append(round_idx + 1)
        results['mae'].append(metrics['mae'])
        results['rmse'].append(metrics['rmse'])
        results['train_loss'].append(avg_train_loss)
    
    return results


def run_fednova(args, clients: List[FedNovaClient], server: FedNovaServer,
                test_loader: DataLoader) -> Dict:
    """Run FedNova training."""
    
    print(f"\n{'='*50}")
    print(f"Running FedNova")
    print(f"{'='*50}\n")
    
    results = {'rounds': [], 'mae': [], 'rmse': [], 'train_loss': []}
    
    for round_idx in range(args.num_rounds):
        print(f"Round {round_idx + 1}/{args.num_rounds}")
        
        num_selected = max(1, int(args.client_fraction * len(clients)))
        selected_indices = np.random.choice(len(clients), num_selected, replace=False)
        selected_clients = [clients[i] for i in selected_indices]
        
        global_params = server.get_global_parameters()
        for client in selected_clients:
            client.set_parameters(global_params)
        
        client_updates = []
        total_loss = 0.0
        for client in selected_clients:
            update = client.train(epochs=args.local_epochs)
            client_updates.append(update)
            total_loss += update['loss']
        
        avg_train_loss = total_loss / len(selected_clients)
        
        server.aggregate(client_updates)
        
        metrics = evaluate_model(server.global_model, test_loader, args.device)
        
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Test MAE: {metrics['mae']:.4f}, Test RMSE: {metrics['rmse']:.4f}")
        
        results['rounds'].append(round_idx + 1)
        results['mae'].append(metrics['mae'])
        results['rmse'].append(metrics['rmse'])
        results['train_loss'].append(avg_train_loss)
    
    return results


def run_fedopt(args, clients: List[FedOptClient], server: FedOptServer,
               test_loader: DataLoader) -> Dict:
    """Run FedOpt training (FedAdam, FedYogi, FedAdagrad)."""
    
    print(f"\n{'='*50}")
    print(f"Running FedOpt ({args.fedopt_optimizer.upper()})")
    print(f"{'='*50}\n")
    
    results = {'rounds': [], 'mae': [], 'rmse': [], 'train_loss': []}
    
    for round_idx in range(args.num_rounds):
        print(f"Round {round_idx + 1}/{args.num_rounds}")
        
        num_selected = max(1, int(args.client_fraction * len(clients)))
        selected_indices = np.random.choice(len(clients), num_selected, replace=False)
        selected_clients = [clients[i] for i in selected_indices]
        
        global_params = server.get_global_parameters()
        for client in selected_clients:
            client.set_parameters(global_params)
        
        client_updates = []
        total_loss = 0.0
        for client in selected_clients:
            update = client.train(epochs=args.local_epochs)
            client_updates.append(update)
            total_loss += update['loss']
        
        avg_train_loss = total_loss / len(selected_clients)
        
        server.aggregate(client_updates)
        
        metrics = evaluate_model(server.global_model, test_loader, args.device)
        
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Test MAE: {metrics['mae']:.4f}, Test RMSE: {metrics['rmse']:.4f}")
        
        results['rounds'].append(round_idx + 1)
        results['mae'].append(metrics['mae'])
        results['rmse'].append(metrics['rmse'])
        results['train_loss'].append(avg_train_loss)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Federated Learning for Traffic Prediction')
    
    # Dataset settings
    parser.add_argument('--dataset', type=str, default='sumo', 
                       choices=['sumo', 'metr-la', 'pems-bay'],
                       help='Dataset to use')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to dataset file')
    parser.add_argument('--seq_len', type=int, default=12,
                       help='Input sequence length')
    parser.add_argument('--pred_horizon', type=int, default=3,
                       help='Prediction horizon')
    
    # Model settings
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'gru'],
                       help='Model architecture')
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2,
                       help='Number of RNN layers')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    
    # Federated learning settings
    parser.add_argument('--algorithm', type=str, default='fedavg',
                       choices=['fedavg', 'fedprox', 'scaffold', 'fednova', 'fedopt'],
                       help='Federated learning algorithm')
    parser.add_argument('--num_clients', type=int, default=10,
                       help='Number of federated clients')
    parser.add_argument('--num_rounds', type=int, default=100,
                       help='Number of federated rounds')
    parser.add_argument('--local_epochs', type=int, default=5,
                       help='Number of local epochs per round')
    parser.add_argument('--client_fraction', type=float, default=1.0,
                       help='Fraction of clients selected per round')
    parser.add_argument('--partition', type=str, default='iid', choices=['iid', 'non-iid'],
                       help='Data partitioning strategy')
    
    # Training settings
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for local training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Local learning rate')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device for training')
    
    # Algorithm-specific settings
    parser.add_argument('--mu', type=float, default=0.01,
                       help='FedProx proximal term coefficient')
    parser.add_argument('--server_lr', type=float, default=1.0,
                       help='FedOpt server learning rate')
    parser.add_argument('--fedopt_optimizer', type=str, default='adam',
                       choices=['adam', 'yogi', 'adagrad'],
                       help='FedOpt server optimizer')
    parser.add_argument('--beta1', type=float, default=0.9,
                       help='FedOpt beta1 parameter')
    parser.add_argument('--beta2', type=float, default=0.99,
                       help='FedOpt beta2 parameter')
    parser.add_argument('--tau', type=float, default=1e-3,
                       help='FedOpt epsilon/tau parameter')
    
    # Output settings
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='Directory to save results')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset
    print(f"Loading {args.dataset.upper()} dataset...")
    if args.dataset == 'sumo':
        loader = SUMODatasetLoader(args.data_path, args.seq_len, args.pred_horizon)
    elif args.dataset == 'metr-la':
        loader = METRLADatasetLoader(args.data_path, args.seq_len, args.pred_horizon)
    elif args.dataset == 'pems-bay':
        loader = PEMSBAYDatasetLoader(args.data_path, args.seq_len, args.pred_horizon)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    
    train_dataset, val_dataset, test_dataset = loader.create_datasets()
    
    # Get dataset dimensions (from first sample)
    sample_x, sample_y = train_dataset[0]
    num_nodes = sample_x.shape[1]
    num_features = sample_x.shape[2]
    
    print(f"Dataset loaded: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")
    print(f"Num nodes: {num_nodes}, Num features: {num_features}")
    
    # Partition data among clients
    if args.partition == 'iid':
        client_indices = partition_data_iid(train_dataset, args.num_clients)
    else:
        client_indices = partition_data_non_iid(train_dataset, args.num_clients)
    
    print(f"Data partitioned ({args.partition.upper()}) among {args.num_clients} clients")
    
    # Create test loader for evaluation
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create global model
    if args.model == 'lstm':
        global_model = TrafficLSTM(
            num_nodes=num_nodes,
            num_features=num_features,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            pred_horizon=args.pred_horizon,
            dropout=args.dropout
        )
    elif args.model == 'gru':
        global_model = TrafficGRU(
            num_nodes=num_nodes,
            num_features=num_features,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            pred_horizon=args.pred_horizon,
            dropout=args.dropout
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    print(f"Model created: {args.model.upper()}")
    print(f"Total parameters: {sum(p.numel() for p in global_model.parameters())}")
    
    # Run federated learning based on algorithm
    if args.algorithm == 'fedavg':
        # Create clients and server
        clients = [
            FedAvgClient(
                client_id=i,
                model=global_model,
                dataset=train_dataset,
                indices=client_indices[i],
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                device=args.device
            )
            for i in range(args.num_clients)
        ]
        server = FedAvgServer(global_model, device=args.device)
        
        results = run_fedavg(args, clients, server, test_loader)
        
    elif args.algorithm == 'fedprox':
        clients = [
            FedProxClient(
                client_id=i,
                model=global_model,
                dataset=train_dataset,
                indices=client_indices[i],
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                mu=args.mu,
                device=args.device
            )
            for i in range(args.num_clients)
        ]
        server = FedProxServer(global_model, device=args.device)
        
        results = run_fedprox(args, clients, server, test_loader)
        
    elif args.algorithm == 'scaffold':
        clients = [
            SCAFFOLDClient(
                client_id=i,
                model=global_model,
                dataset=train_dataset,
                indices=client_indices[i],
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                device=args.device
            )
            for i in range(args.num_clients)
        ]
        server = SCAFFOLDServer(global_model, device=args.device)
        
        results = run_scaffold(args, clients, server, test_loader)
        
    elif args.algorithm == 'fednova':
        clients = [
            FedNovaClient(
                client_id=i,
                model=global_model,
                dataset=train_dataset,
                indices=client_indices[i],
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                device=args.device
            )
            for i in range(args.num_clients)
        ]
        server = FedNovaServer(global_model, device=args.device)
        
        results = run_fednova(args, clients, server, test_loader)
        
    elif args.algorithm == 'fedopt':
        clients = [
            FedOptClient(
                client_id=i,
                model=global_model,
                dataset=train_dataset,
                indices=client_indices[i],
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                device=args.device
            )
            for i in range(args.num_clients)
        ]
        server = FedOptServer(
            model=global_model,
            optimizer_name=args.fedopt_optimizer,
            server_lr=args.server_lr,
            beta1=args.beta1,
            beta2=args.beta2,
            tau=args.tau,
            device=args.device
        )
        
        results = run_fedopt(args, clients, server, test_loader)
    
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")
    
    # Save results
    output_file = os.path.join(
        args.output_dir,
        f"{args.algorithm}_{args.dataset}_{args.partition}_results.json"
    )
    
    with open(output_file, 'w') as f:
        json.dump({
            'args': vars(args),
            'results': results
        }, f, indent=2)
    
    print(f"\nResults saved to {output_file}")
    print(f"Final Test MAE: {results['mae'][-1]:.4f}")
    print(f"Final Test RMSE: {results['rmse'][-1]:.4f}")


if __name__ == '__main__':
    main()