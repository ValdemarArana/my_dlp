import os
import json
import argparse
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np


path_lcurve = "plots/1d_lcurve_top.png"
path_lrate = "plots/1d_lrate_all.png"
# ==========================================
# 0. Setup Command Line Arguments
# ==========================================
parser = argparse.ArgumentParser(description="Plot Habrok sweep results.")
parser.add_argument('--top', type=int, default=None, 
                    help="Number of top models to plot (e.g., 5). If omitted, plots all.")
args = parser.parse_args()

RESULTS_DIR = 'sweep_results'
print(f"Reading results from {RESULTS_DIR}...\n")

# ==========================================
# 1. Load and Sort Data
# ==========================================
all_results = []
for filename in os.listdir(RESULTS_DIR):
    if filename.endswith('.json'):
        filepath = os.path.join(RESULTS_DIR, filename)
        with open(filepath, 'r') as f:
            data = json.load(f)
            all_results.append(data)

# Sort from Best (lowest error) to Worst
all_results.sort(key=lambda x: x['final_test_error'])

# ==========================================
# 2. Print Leaderboard
# ==========================================
print("🏆 SWEEP LEADERBOARD 🏆")
print("-" * 80)
print(f"{'Rank':<5} | {'Task ID':<8} | {'Test Error':<12} | {'Modes':<6} | {'Width':<6} | {'LR':<8}")
print("-" * 80)
for i, res in enumerate(all_results):
    p = res['parameters']
    print(f"{i+1:<5} | #{res['task_id']:<7} | {res['final_test_error']:.6f}   | {p['modes']:<6} | {p['width']:<6} | {p['learning_rate']:<8}")
print("-" * 80)

# ==========================================
# PLOT 1: Scatter Plot (LR vs Final Error)
# ==========================================
plt.figure(figsize=(10, 6))
lrs = [r['parameters']['learning_rate'] for r in all_results]
errors = [r['final_test_error'] for r in all_results]

plt.scatter(lrs, errors, color='royalblue', s=100, alpha=0.8, edgecolors='black')

for r in all_results:
    lr = r['parameters']['learning_rate']
    err = r['final_test_error']
    label = f"M:{r['parameters']['modes']}, W:{r['parameters']['width']}"
    plt.annotate(label, (lr, err), xytext=(8, -3), textcoords='offset points', fontsize=9)

plt.xlabel('Learning Rate', fontsize=12, fontweight='bold')
plt.ylabel('Final Test Error', fontsize=12, fontweight='bold')
plt.title('Hyperparameter Performance: Test Error vs. Learning Rate', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.6)

plt.savefig(path_lrate, bbox_inches='tight', dpi=150)
print(f"\n✅ Scatter plot saved to: {path_lrate}")

# ==========================================
# PLOT 2: Learning Curves (Dynamic)
# ==========================================
plt.figure(figsize=(14, 8))

# Figure out how many lines we are actually plotting
if args.top is not None:
    results_to_plot = all_results[:args.top]
    file_name = path_lcurve
    plot_title = f"Learning Curves for Top Models"
else:
    results_to_plot = all_results
    file_name = path_lcurve
    plot_title = f"Learning Curves for All {len(all_results)} Models"

# Generate colors based ONLY on the number of lines we are drawing
colors = cm.tab20(np.linspace(0, 1, len(results_to_plot)))

for i, res in enumerate(results_to_plot):
    test_curve = res.get('learning_curve_test', [])
    if not test_curve:
        continue
        
    p = res['parameters']
    epochs = range(1, len(test_curve) + 1)
    label = f"#{i+1} (LR: {p['learning_rate']}, M: {p['modes']}, W: {p['width']})"
    
    plt.plot(epochs, test_curve, label=label, linewidth=2, color=colors[i], alpha=0.8)

plt.yscale('log')
plt.xlabel('Epochs', fontsize=12, fontweight='bold')
plt.ylabel('Test Error (Log Scale)', fontsize=12, fontweight='bold')
plt.title(plot_title, fontsize=14)
plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
plt.grid(True, linestyle='--', alpha=0.6)

plt.savefig(file_name, bbox_inches='tight', dpi=150)
print(f"✅ Learning curves saved to: {file_name}")