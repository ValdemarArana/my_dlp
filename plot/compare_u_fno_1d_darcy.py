import numpy as np
import matplotlib.pyplot as plt
import os

################################################################
# Configuration
################################################################
FNO_FILE = 'fno_1d_predictions.npz'
UFNO_FILE = 'ufno_1d_predictions.npz'
OUTPUT_DIR = 'plots/compare_unfo_1d'
NUM_SAMPLES_TO_PLOT = 5  # Change to plot more or fewer samples

def compute_relative_l2(true, pred):
    """Computes the relative L2 error for a single 1D prediction."""
    return np.linalg.norm(pred - true) / np.linalg.norm(true)

################################################################
# Processing
################################################################
# 1. Create a clean folder for the images
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Load the data
print(f"Loading data from {FNO_FILE} and {UFNO_FILE}...")
try:
    fno_data = np.load(FNO_FILE)
    ufno_data = np.load(UFNO_FILE)
except FileNotFoundError as e:
    print(f"Error loading files: {e}. Please ensure both .npz files exist.")
    exit()

inputs = fno_data['input_coeff']
trues = fno_data['true_sol']
fno_preds = fno_data['pred_sol']
ufno_preds = ufno_data['pred_sol']

# 3. Shape safety check (fixes the previous broadcasting error)
if fno_preds.ndim == 1:
    fno_preds = fno_preds.reshape(trues.shape)
if ufno_preds.ndim == 1:
    ufno_preds = ufno_preds.reshape(trues.shape)

# 4. Dynamically check limits
max_samples = inputs.shape[0]
samples_to_plot = min(NUM_SAMPLES_TO_PLOT, max_samples)

spatial_res = inputs.shape[1] 
x_axis = np.linspace(0, 1, spatial_res) 

print(f"1D Spatial Resolution: {spatial_res} points")
print(f"Generating side-by-side plots for {samples_to_plot} samples...")

# 5. Loop through and plot each sample
for i in range(samples_to_plot):
    
    input_field = inputs[i, :, 0] 
    true_field = trues[i].flatten()
    fno_field = fno_preds[i].flatten()
    ufno_field = ufno_preds[i].flatten()
    
    # Calculate Arrays
    err_fno = np.abs(true_field - fno_field)
    err_ufno = np.abs(true_field - ufno_field)

    # Calculate Metrics for this specific sample
    fno_l2 = compute_relative_l2(true_field, fno_field)
    ufno_l2 = compute_relative_l2(true_field, ufno_field)

    # Set up the Matplotlib figure
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle(f"Sample {i} Comparison: FNO vs. U-FNO", fontsize=16, y=1.02)

    # --- Plot 1: Input Coefficient ---
    axes[0].plot(x_axis, input_field, color='black', linewidth=1.5)
    axes[0].set_title(f"Input Coefficient $a(x)$", fontsize=14)
    axes[0].grid(True, alpha=0.3)

    # --- Plot 2: Ground Truth vs Predictions ---
    axes[1].plot(x_axis, true_field, label="True $u(x)$", color='black', linestyle='dashed', linewidth=2)
    axes[1].plot(x_axis, fno_field, label="FNO", color='blue', alpha=0.7, linewidth=1.5)
    axes[1].plot(x_axis, ufno_field, label="U-FNO", color='red', alpha=0.7, linewidth=1.5)
    axes[1].set_title(f"Truth vs. Predictions", fontsize=14)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # --- Plot 3: Absolute Errors & Metrics ---
    axes[2].plot(x_axis, err_fno, label="FNO Error", color='blue', alpha=0.6, linewidth=1.5)
    axes[2].plot(x_axis, err_ufno, label="U-FNO Error", color='red', alpha=0.8, linewidth=1.5)
    axes[2].fill_between(x_axis, err_fno, color='blue', alpha=0.1)
    axes[2].fill_between(x_axis, err_ufno, color='red', alpha=0.1)
    axes[2].set_title(f"Absolute Error |True - Pred|", fontsize=14)
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)
    
    # Add a text box with the metrics
    metrics_text = (
        f"Relative L2 Error:\n"
        f"FNO:    {fno_l2:.4f}\n"
        f"U-FNO: {ufno_l2:.4f}"
    )
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    axes[2].text(0.05, 0.95, metrics_text, transform=axes[2].transAxes, fontsize=12,
                 verticalalignment='top', bbox=props, fontfamily='monospace')

    plt.tight_layout()
    
    # Save the figure
    save_path = os.path.join(OUTPUT_DIR, f'sample_{i:03d}.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig) 
    
    print(f"[{i+1}/{samples_to_plot}] Saved {save_path} (FNO L2: {fno_l2:.4f} | U-FNO L2: {ufno_l2:.4f})")

print(f"\nAll done! Check the '{OUTPUT_DIR}' folder.")