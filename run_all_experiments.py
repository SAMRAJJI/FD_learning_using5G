"""
FIXED: Run comprehensive federated learning experiments on all datasets
Uses sys.executable to ensure correct Python interpreter
"""

import subprocess
import os
import time
import sys

def run_experiment(dataset, data_path, algorithm, **kwargs):
    """Run a single experiment using the current Python interpreter"""
    
    cmd = [
        sys.executable,  # Use the same Python that's running this script
        "train_federated.py",
        "--dataset", dataset,
        "--data_path", data_path,
        "--algorithm", algorithm,
    ]
    
    # Add additional arguments
    for key, value in kwargs.items():
        cmd.extend([f"--{key}", str(value)])
    
    print(f"\n{'='*60}")
    print(f"Running: {dataset.upper()} - {algorithm.upper()}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        subprocess.run(cmd, check=True)
        elapsed = time.time() - start_time
        print(f"✅ Completed in {elapsed:.2f} seconds")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed: {e}")
        return False


def main():
    """Run all experiments"""
    
    print("\n" + "="*60)
    print("🚀 RUNNING COMPREHENSIVE FEDERATED LEARNING EXPERIMENTS")
    print("="*60)
    print(f"Using Python: {sys.executable}")
    print()
    
    # Dataset configurations
    datasets = {
        'metr-la': './data/processed/metr_la_processed.h5',
        'pems-bay': './data/processed/pems_bay_processed.h5',
        'sumo': './data/processed/sumo_processed.csv'
    }
    
    # Algorithms to test
    algorithms = ['fedavg', 'fedprox', 'scaffold', 'fednova', 'fedopt']
    
    # Experiment settings
    experiment_settings = {
        'num_clients': 10,
        'num_rounds': 100,
        'local_epochs': 5,
        'batch_size': 32,
        'learning_rate': 0.001,
        'client_fraction': 1.0,
        'partition': 'iid'
    }
    
    # Algorithm-specific settings
    algo_specific = {
        'fedprox': {'mu': 0.01},
        'fedopt': {'server_lr': 0.01, 'fedopt_optimizer': 'adam'}
    }
    
    results = []
    
    # Run experiments for each dataset and algorithm
    for dataset_name, data_path in datasets.items():
        
        # Check if dataset file exists
        if not os.path.exists(data_path):
            print(f"\n⚠️ Skipping {dataset_name}: File not found at {data_path}")
            continue
        
        for algorithm in algorithms:
            
            # Merge settings
            settings = experiment_settings.copy()
            if algorithm in algo_specific:
                settings.update(algo_specific[algorithm])
            
            # Run experiment
            success = run_experiment(
                dataset=dataset_name if dataset_name != 'sumo' else 'sumo',
                data_path=data_path,
                algorithm=algorithm,
                **settings
            )
            
            results.append({
                'dataset': dataset_name,
                'algorithm': algorithm,
                'success': success
            })
    
    # Print summary
    print("\n" + "="*60)
    print("📊 EXPERIMENT SUMMARY")
    print("="*60)
    
    for result in results:
        status = "✅" if result['success'] else "❌"
        print(f"{status} {result['dataset'].upper():<15} - {result['algorithm'].upper()}")
    
    successful = sum(1 for r in results if r['success'])
    total = len(results)
    print(f"\n✅ Completed: {successful}/{total} experiments")
    
    print("\n💾 Results saved to: ./results/")
    print("📊 Run 'python create_visualizations.py' to generate plots and tables")


if __name__ == '__main__':
    main()