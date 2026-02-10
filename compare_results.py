"""
Compare results from different federated learning algorithms
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

def load_results(results_dir='./results'):
    """Load all result JSON files"""
    
    algorithms = ['fedavg', 'fedprox', 'scaffold', 'fednova', 'fedopt']
    all_results = {}
    
    for algo in algorithms:
        # Try to find the result file for this algorithm
        for filename in os.listdir(results_dir):
            if filename.startswith(algo) and filename.endswith('.json'):
                filepath = os.path.join(results_dir, filename)
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    all_results[algo] = data['results']
                    print(f"✅ Loaded: {filename}")
                break
    
    return all_results


def print_comparison_table(all_results):
    """Print a nice comparison table"""
    
    print("\n" + "="*80)
    print("📊 FEDERATED LEARNING ALGORITHMS COMPARISON")
    print("="*80)
    print()
    
    # Header
    print(f"{'Algorithm':<15} {'Final MAE':<15} {'Final RMSE':<15} {'Best MAE':<15} {'Best RMSE':<15}")
    print("-"*80)
    
    best_final_mae = float('inf')
    best_algo_mae = ""
    
    best_final_rmse = float('inf')
    best_algo_rmse = ""
    
    # Results for each algorithm
    for algo, results in all_results.items():
        final_mae = results['mae'][-1]
        final_rmse = results['rmse'][-1]
        best_mae = min(results['mae'])
        best_rmse = min(results['rmse'])
        
        print(f"{algo.upper():<15} {final_mae:<15.4f} {final_rmse:<15.4f} {best_mae:<15.4f} {best_rmse:<15.4f}")
        
        # Track best
        if final_mae < best_final_mae:
            best_final_mae = final_mae
            best_algo_mae = algo
        
        if final_rmse < best_final_rmse:
            best_final_rmse = final_rmse
            best_algo_rmse = algo
    
    print("-"*80)
    print(f"\n🏆 WINNER (Best Final MAE): {best_algo_mae.upper()} with MAE = {best_final_mae:.4f}")
    print(f"🏆 WINNER (Best Final RMSE): {best_algo_rmse.upper()} with RMSE = {best_final_rmse:.4f}")
    print()


def plot_comparison(all_results, save_path='./results/comparison_plots.png'):
    """Create comparison plots"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Federated Learning Algorithms Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: MAE over rounds
    ax1 = axes[0, 0]
    for algo, results in all_results.items():
        ax1.plot(results['rounds'], results['mae'], marker='o', label=algo.upper(), linewidth=2)
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('MAE', fontsize=12)
    ax1.set_title('Test MAE over Training Rounds', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: RMSE over rounds
    ax2 = axes[0, 1]
    for algo, results in all_results.items():
        ax2.plot(results['rounds'], results['rmse'], marker='s', label=algo.upper(), linewidth=2)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('RMSE', fontsize=12)
    ax2.set_title('Test RMSE over Training Rounds', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training Loss over rounds
    ax3 = axes[1, 0]
    for algo, results in all_results.items():
        ax3.plot(results['rounds'], results['train_loss'], marker='^', label=algo.upper(), linewidth=2)
    ax3.set_xlabel('Round', fontsize=12)
    ax3.set_ylabel('Training Loss', fontsize=12)
    ax3.set_title('Training Loss over Rounds', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Final comparison bar chart
    ax4 = axes[1, 1]
    algos = list(all_results.keys())
    final_maes = [all_results[algo]['mae'][-1] for algo in algos]
    final_rmses = [all_results[algo]['rmse'][-1] for algo in algos]
    
    x = np.arange(len(algos))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, final_maes, width, label='MAE', alpha=0.8)
    bars2 = ax4.bar(x + width/2, final_rmses, width, label='RMSE', alpha=0.8)
    
    ax4.set_xlabel('Algorithm', fontsize=12)
    ax4.set_ylabel('Error', fontsize=12)
    ax4.set_title('Final Test Errors Comparison', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels([a.upper() for a in algos])
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 Plots saved to: {save_path}")
    plt.show()


def calculate_improvement(all_results):
    """Calculate improvement over baseline (FedAvg)"""
    
    if 'fedavg' not in all_results:
        print("⚠️ FedAvg results not found. Cannot calculate improvement.")
        return
    
    baseline_mae = all_results['fedavg']['mae'][-1]
    baseline_rmse = all_results['fedavg']['rmse'][-1]
    
    print("\n" + "="*80)
    print("📈 IMPROVEMENT OVER BASELINE (FedAvg)")
    print("="*80)
    print()
    print(f"Baseline FedAvg - MAE: {baseline_mae:.4f}, RMSE: {baseline_rmse:.4f}")
    print()
    print(f"{'Algorithm':<15} {'MAE Improvement':<20} {'RMSE Improvement':<20}")
    print("-"*80)
    
    for algo, results in all_results.items():
        if algo == 'fedavg':
            continue
        
        final_mae = results['mae'][-1]
        final_rmse = results['rmse'][-1]
        
        mae_improvement = ((baseline_mae - final_mae) / baseline_mae) * 100
        rmse_improvement = ((baseline_rmse - final_rmse) / baseline_rmse) * 100
        
        mae_str = f"{mae_improvement:+.2f}%" if mae_improvement != 0 else "0.00%"
        rmse_str = f"{rmse_improvement:+.2f}%" if rmse_improvement != 0 else "0.00%"
        
        # Add emoji for better/worse
        mae_emoji = "📈" if mae_improvement > 0 else "📉" if mae_improvement < 0 else "➡️"
        rmse_emoji = "📈" if rmse_improvement > 0 else "📉" if rmse_improvement < 0 else "➡️"
        
        print(f"{algo.upper():<15} {mae_emoji} {mae_str:<17} {rmse_emoji} {rmse_str:<17}")
    
    print()


def generate_summary_report(all_results, save_path='./results/comparison_report.txt'):
    """Generate a text summary report"""
    
    with open(save_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("FEDERATED LEARNING ALGORITHMS COMPARISON REPORT\n")
        f.write("="*80 + "\n\n")
        
        # Summary statistics
        f.write("FINAL RESULTS SUMMARY\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Algorithm':<15} {'Final MAE':<15} {'Final RMSE':<15} {'Avg MAE':<15} {'Avg RMSE':<15}\n")
        f.write("-"*80 + "\n")
        
        best_algo = None
        best_mae = float('inf')
        
        for algo, results in all_results.items():
            final_mae = results['mae'][-1]
            final_rmse = results['rmse'][-1]
            avg_mae = np.mean(results['mae'])
            avg_rmse = np.mean(results['rmse'])
            
            f.write(f"{algo.upper():<15} {final_mae:<15.4f} {final_rmse:<15.4f} {avg_mae:<15.4f} {avg_rmse:<15.4f}\n")
            
            if final_mae < best_mae:
                best_mae = final_mae
                best_algo = algo
        
        f.write("\n\n")
        f.write("WINNER\n")
        f.write("-"*80 + "\n")
        f.write(f"Best Algorithm: {best_algo.upper()}\n")
        f.write(f"Final MAE: {best_mae:.4f}\n")
        
        # Convergence analysis
        f.write("\n\n")
        f.write("CONVERGENCE ANALYSIS\n")
        f.write("-"*80 + "\n")
        
        for algo, results in all_results.items():
            initial_mae = results['mae'][0]
            final_mae = results['mae'][-1]
            reduction = ((initial_mae - final_mae) / initial_mae) * 100
            
            f.write(f"\n{algo.upper()}:\n")
            f.write(f"  Initial MAE: {initial_mae:.4f}\n")
            f.write(f"  Final MAE: {final_mae:.4f}\n")
            f.write(f"  Reduction: {reduction:.2f}%\n")
    
    print(f"\n📄 Summary report saved to: {save_path}")


def main():
    """Main comparison function"""
    
    print("\n🔍 Loading results from all algorithms...\n")
    
    # Load all results
    all_results = load_results('./results')
    
    if len(all_results) == 0:
        print("❌ No results found! Make sure you have run the experiments first.")
        print("   Expected files in ./results/ folder like:")
        print("   - fedavg_sumo_iid_results.json")
        print("   - fedprox_sumo_iid_results.json")
        print("   - etc.")
        return
    
    print(f"\n✅ Found {len(all_results)} algorithm results\n")
    
    # Print comparison table
    print_comparison_table(all_results)
    
    # Calculate improvement over baseline
    calculate_improvement(all_results)
    
    # Generate summary report
    generate_summary_report(all_results)
    
    # Create plots
    print("\n📊 Generating comparison plots...")
    try:
        plot_comparison(all_results)
        print("✅ Plots created successfully!")
    except Exception as e:
        print(f"⚠️ Could not create plots: {e}")
        print("   Try installing matplotlib: pip install matplotlib")


if __name__ == '__main__':
    main()