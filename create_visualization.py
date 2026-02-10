"""
Create publication-quality visualizations and evaluation metrics
for federated learning research
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import pandas as pd

# Set publication-quality style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'


def load_all_results(results_dir='./results'):
    """Load all experimental results"""
    
    all_data = {}
    
    for filename in os.listdir(results_dir):
        if filename.endswith('.json'):
            parts = filename.replace('.json', '').split('_')
            algorithm = parts[0]
            dataset = parts[1]
            
            if dataset not in all_data:
                all_data[dataset] = {}
            
            filepath = os.path.join(results_dir, filename)
            with open(filepath, 'r') as f:
                data = json.load(f)
                all_data[dataset][algorithm] = data['results']
    
    return all_data


def create_convergence_plots(all_data, save_dir='./figures'):
    """Create convergence plots for each dataset"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    for dataset, algorithms in all_data.items():
        
        fig = plt.figure(figsize=(14, 5))
        gs = GridSpec(1, 3, figure=fig)
        
        # MAE plot
        ax1 = fig.add_subplot(gs[0, 0])
        for algo, results in algorithms.items():
            ax1.plot(results['rounds'], results['mae'], 
                    marker='o', label=algo.upper(), linewidth=2, markersize=4)
        ax1.set_xlabel('Communication Round', fontweight='bold')
        ax1.set_ylabel('Test MAE', fontweight='bold')
        ax1.set_title(f'{dataset.upper()} - Test MAE Convergence', fontweight='bold')
        ax1.legend(frameon=True, shadow=True)
        ax1.grid(True, alpha=0.3)
        
        # RMSE plot
        ax2 = fig.add_subplot(gs[0, 1])
        for algo, results in algorithms.items():
            ax2.plot(results['rounds'], results['rmse'], 
                    marker='s', label=algo.upper(), linewidth=2, markersize=4)
        ax2.set_xlabel('Communication Round', fontweight='bold')
        ax2.set_ylabel('Test RMSE', fontweight='bold')
        ax2.set_title(f'{dataset.upper()} - Test RMSE Convergence', fontweight='bold')
        ax2.legend(frameon=True, shadow=True)
        ax2.grid(True, alpha=0.3)
        
        # Training Loss plot
        ax3 = fig.add_subplot(gs[0, 2])
        for algo, results in algorithms.items():
            ax3.plot(results['rounds'], results['train_loss'], 
                    marker='^', label=algo.upper(), linewidth=2, markersize=4)
        ax3.set_xlabel('Communication Round', fontweight='bold')
        ax3.set_ylabel('Training Loss', fontweight='bold')
        ax3.set_title(f'{dataset.upper()} - Training Loss', fontweight='bold')
        ax3.legend(frameon=True, shadow=True)
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/convergence_{dataset}.png', bbox_inches='tight')
        print(f"✅ Saved: {save_dir}/convergence_{dataset}.png")
        plt.close()


def create_comparison_heatmap(all_data, save_dir='./figures'):
    """Create heatmap comparing all algorithms across datasets"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Prepare data for heatmap
    datasets = list(all_data.keys())
    algorithms = list(next(iter(all_data.values())).keys())
    
    # MAE heatmap
    mae_matrix = []
    for dataset in datasets:
        row = []
        for algo in algorithms:
            if algo in all_data[dataset]:
                final_mae = all_data[dataset][algo]['mae'][-1]
                row.append(final_mae)
            else:
                row.append(np.nan)
        mae_matrix.append(row)
    
    # RMSE heatmap
    rmse_matrix = []
    for dataset in datasets:
        row = []
        for algo in algorithms:
            if algo in all_data[dataset]:
                final_rmse = all_data[dataset][algo]['rmse'][-1]
                row.append(final_rmse)
            else:
                row.append(np.nan)
        rmse_matrix.append(row)
    
    # Create heatmaps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # MAE heatmap
    sns.heatmap(mae_matrix, annot=True, fmt='.4f', cmap='YlOrRd_r',
                xticklabels=[a.upper() for a in algorithms],
                yticklabels=[d.upper() for d in datasets],
                ax=ax1, cbar_kws={'label': 'MAE'})
    ax1.set_title('Final Test MAE Comparison', fontweight='bold', fontsize=12)
    ax1.set_xlabel('Algorithm', fontweight='bold')
    ax1.set_ylabel('Dataset', fontweight='bold')
    
    # RMSE heatmap
    sns.heatmap(rmse_matrix, annot=True, fmt='.4f', cmap='YlOrRd_r',
                xticklabels=[a.upper() for a in algorithms],
                yticklabels=[d.upper() for d in datasets],
                ax=ax2, cbar_kws={'label': 'RMSE'})
    ax2.set_title('Final Test RMSE Comparison', fontweight='bold', fontsize=12)
    ax2.set_xlabel('Algorithm', fontweight='bold')
    ax2.set_ylabel('Dataset', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/comparison_heatmap.png', bbox_inches='tight')
    print(f"✅ Saved: {save_dir}/comparison_heatmap.png")
    plt.close()


def create_bar_charts(all_data, save_dir='./figures'):
    """Create bar charts for final performance comparison"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    datasets = list(all_data.keys())
    algorithms = list(next(iter(all_data.values())).keys())
    
    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 5 * len(datasets)))
    
    if len(datasets) == 1:
        axes = axes.reshape(1, -1)
    
    for idx, dataset in enumerate(datasets):
        
        # Collect data
        mae_data = []
        rmse_data = []
        algo_labels = []
        
        for algo in algorithms:
            if algo in all_data[dataset]:
                mae_data.append(all_data[dataset][algo]['mae'][-1])
                rmse_data.append(all_data[dataset][algo]['rmse'][-1])
                algo_labels.append(algo.upper())
        
        # MAE bar chart
        ax_mae = axes[idx, 0]
        bars_mae = ax_mae.bar(algo_labels, mae_data, color=sns.color_palette("husl", len(algo_labels)), 
                              edgecolor='black', linewidth=1.2)
        ax_mae.set_ylabel('MAE', fontweight='bold')
        ax_mae.set_title(f'{dataset.upper()} - Final Test MAE', fontweight='bold')
        ax_mae.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars_mae:
            height = bar.get_height()
            ax_mae.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # RMSE bar chart
        ax_rmse = axes[idx, 1]
        bars_rmse = ax_rmse.bar(algo_labels, rmse_data, color=sns.color_palette("husl", len(algo_labels)),
                               edgecolor='black', linewidth=1.2)
        ax_rmse.set_ylabel('RMSE', fontweight='bold')
        ax_rmse.set_title(f'{dataset.upper()} - Final Test RMSE', fontweight='bold')
        ax_rmse.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars_rmse:
            height = bar.get_height()
            ax_rmse.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/final_performance_bars.png', bbox_inches='tight')
    print(f"✅ Saved: {save_dir}/final_performance_bars.png")
    plt.close()


def create_latex_table(all_data, save_dir='./tables'):
    """Create LaTeX table for research paper"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    datasets = list(all_data.keys())
    algorithms = list(next(iter(all_data.values())).keys())
    
    # Create table content
    table_lines = []
    table_lines.append("\\begin{table}[htbp]")
    table_lines.append("\\centering")
    table_lines.append("\\caption{Performance Comparison of Federated Learning Algorithms on Traffic Prediction Datasets}")
    table_lines.append("\\label{tab:results}")
    table_lines.append("\\begin{tabular}{l|cc|cc|cc}")
    table_lines.append("\\hline")
    
    # Header
    header = "\\textbf{Algorithm}"
    for dataset in datasets:
        header += f" & \\multicolumn{{2}}{{c|}}{{\\textbf{{{dataset.upper()}}}}}"
    table_lines.append(header + " \\\\")
    
    # Sub-header
    subheader = ""
    for dataset in datasets:
        subheader += " & \\textbf{MAE} & \\textbf{RMSE}"
    table_lines.append(subheader + " \\\\")
    table_lines.append("\\hline")
    
    # Data rows
    for algo in algorithms:
        row = f"\\textbf{{{algo.upper()}}}"
        
        for dataset in datasets:
            if algo in all_data[dataset]:
                mae = all_data[dataset][algo]['mae'][-1]
                rmse = all_data[dataset][algo]['rmse'][-1]
                
                # Find best values for bolding
                all_maes = [all_data[dataset][a]['mae'][-1] for a in algorithms if a in all_data[dataset]]
                all_rmses = [all_data[dataset][a]['rmse'][-1] for a in algorithms if a in all_data[dataset]]
                
                best_mae = min(all_maes)
                best_rmse = min(all_rmses)
                
                # Bold if best
                mae_str = f"\\textbf{{{mae:.4f}}}" if mae == best_mae else f"{mae:.4f}"
                rmse_str = f"\\textbf{{{rmse:.4f}}}" if rmse == best_rmse else f"{rmse:.4f}"
                
                row += f" & {mae_str} & {rmse_str}"
            else:
                row += " & -- & --"
        
        table_lines.append(row + " \\\\")
    
    table_lines.append("\\hline")
    table_lines.append("\\end{tabular}")
    table_lines.append("\\end{table}")
    
    # Save to file
    latex_path = os.path.join(save_dir, 'results_table.tex')
    with open(latex_path, 'w') as f:
        f.write('\n'.join(table_lines))
    
    print(f"✅ Saved: {latex_path}")


def create_csv_table(all_data, save_dir='./tables'):
    """Create CSV table for easy viewing"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    datasets = list(all_data.keys())
    algorithms = list(next(iter(all_data.values())).keys())
    
    # Prepare data
    rows = []
    
    for dataset in datasets:
        for algo in algorithms:
            if algo in all_data[dataset]:
                final_mae = all_data[dataset][algo]['mae'][-1]
                final_rmse = all_data[dataset][algo]['rmse'][-1]
                best_mae = min(all_data[dataset][algo]['mae'])
                best_rmse = min(all_data[dataset][algo]['rmse'])
                avg_mae = np.mean(all_data[dataset][algo]['mae'])
                avg_rmse = np.mean(all_data[dataset][algo]['rmse'])
                
                rows.append({
                    'Dataset': dataset.upper(),
                    'Algorithm': algo.upper(),
                    'Final MAE': f'{final_mae:.4f}',
                    'Final RMSE': f'{final_rmse:.4f}',
                    'Best MAE': f'{best_mae:.4f}',
                    'Best RMSE': f'{best_rmse:.4f}',
                    'Avg MAE': f'{avg_mae:.4f}',
                    'Avg RMSE': f'{avg_rmse:.4f}'
                })
    
    df = pd.DataFrame(rows)
    
    csv_path = os.path.join(save_dir, 'results_summary.csv')
    df.to_csv(csv_path, index=False)
    
    print(f"✅ Saved: {csv_path}")
    
    # Also print to console
    print("\n" + "="*100)
    print("📊 RESULTS SUMMARY TABLE")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100 + "\n")


def create_improvement_analysis(all_data, save_dir='./tables'):
    """Analyze improvement over baseline (FedAvg)"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    datasets = list(all_data.keys())
    algorithms = [a for a in list(next(iter(all_data.values())).keys()) if a != 'fedavg']
    
    rows = []
    
    for dataset in datasets:
        if 'fedavg' not in all_data[dataset]:
            continue
        
        baseline_mae = all_data[dataset]['fedavg']['mae'][-1]
        baseline_rmse = all_data[dataset]['fedavg']['rmse'][-1]
        
        for algo in algorithms:
            if algo in all_data[dataset]:
                mae = all_data[dataset][algo]['mae'][-1]
                rmse = all_data[dataset][algo]['rmse'][-1]
                
                mae_improvement = ((baseline_mae - mae) / baseline_mae) * 100
                rmse_improvement = ((baseline_rmse - rmse) / baseline_rmse) * 100
                
                rows.append({
                    'Dataset': dataset.upper(),
                    'Algorithm': algo.upper(),
                    'MAE Improvement (%)': f'{mae_improvement:+.2f}',
                    'RMSE Improvement (%)': f'{rmse_improvement:+.2f}'
                })
    
    df = pd.DataFrame(rows)
    
    csv_path = os.path.join(save_dir, 'improvement_analysis.csv')
    df.to_csv(csv_path, index=False)
    
    print(f"✅ Saved: {csv_path}")
    
    # Print to console
    print("\n" + "="*80)
    print("📈 IMPROVEMENT OVER BASELINE (FedAvg)")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80 + "\n")


def main():
    """Generate all visualizations and tables"""
    
    print("\n" + "="*60)
    print("📊 CREATING RESEARCH VISUALIZATIONS AND TABLES")
    print("="*60 + "\n")
    
    # Load results
    print("📂 Loading results...")
    all_data = load_all_results('./results')
    
    if len(all_data) == 0:
        print("❌ No results found! Please run experiments first.")
        return
    
    print(f"✅ Loaded results for {len(all_data)} datasets\n")
    
    # Create visualizations
    print("📊 Creating convergence plots...")
    create_convergence_plots(all_data, save_dir='./figures')
    
    print("📊 Creating comparison heatmap...")
    create_comparison_heatmap(all_data, save_dir='./figures')
    
    print("📊 Creating bar charts...")
    create_bar_charts(all_data, save_dir='./figures')
    
    # Create tables
    print("📋 Creating LaTeX table...")
    create_latex_table(all_data, save_dir='./tables')
    
    print("📋 Creating CSV summary...")
    create_csv_table(all_data, save_dir='./tables')
    
    print("📋 Creating improvement analysis...")
    create_improvement_analysis(all_data, save_dir='./tables')
    
    print("\n" + "="*60)
    print("✅ ALL VISUALIZATIONS AND TABLES CREATED!")
    print("="*60)
    print("\n📁 Output locations:")
    print("   Figures: ./figures/")
    print("   Tables: ./tables/")
    print("\n📊 Generated files:")
    print("   - convergence_*.png (for each dataset)")
    print("   - comparison_heatmap.png")
    print("   - final_performance_bars.png")
    print("   - results_table.tex (for LaTeX papers)")
    print("   - results_summary.csv")
    print("   - improvement_analysis.csv")
    print()


if __name__ == '__main__':
    main()