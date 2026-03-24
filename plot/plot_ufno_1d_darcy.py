import numpy as np
import matplotlib.pyplot as plt
import os

################################################################
# Configuration
################################################################
DATA_FILE = 'ufno_1d_predictions.npz'
OUTPUT_DIR = 'plots_1d'
NUM_SAMPLES_TO_PLOT = 5  # Change to plot more or fewer samples

################################################################
# Processing
################################################################
# 1. Create a clean folder for the images
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Load the data
print(f"Loading data from {DATA_FILE}...")
data = np.load(DATA_FILE)
inputs = data['input_coeff']
trues = data['true_sol']
preds = data['pred_sol']

if preds.ndim == 1:
    preds = np.expand_dims(preds, axis=0)

if preds.shape != trues.shape:
    preds = preds.reshape(trues.shape[0], -1)

# 3. Dynamically check limits
max_samples = inputs.shape[0]
samples_to_plot = min(NUM_SAMPLES_TO_PLOT, max_samples)

# The spatial resolution is the second dimension
spatial_res = inputs.shape[1] 
# Create a standard x-axis from 0 to 1
x_axis = np.linspace(0, 1, spatial_res) 

print(f"1D Spatial Resolution: {spatial_res} points")
print(f"Generating plots for {samples_to_plot} samples...")

# 4. Loop through and plot each sample
for i in range(samples_to_plot):
    
    # In FNO, the input often has 2 channels (coefficient, grid). 
    # We only want to plot the coefficient (channel 0).
    input_field = inputs[i, :, 0] 
    
    # Flatten to ensure they are simple 1D arrays
    true_field = trues[i].flatten()
    pred_field = preds[i].flatten()
    error_field = np.abs(true_field - pred_field)

    # Set up the Matplotlib figure (1 row, 3 columns)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))

    # Plot 1: Input Coefficient a(x)
    axes[0].plot(x_axis, input_field, color='blue', linewidth=2)
    axes[0].set_title(f"Sample {i}: Input Coefficient $a(x)$", fontsize=14)
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Ground Truth vs Prediction (Overlapped!)
    axes[1].plot(x_axis, true_field, label="True $u(x)$", color='black', linestyle='dashed', linewidth=2)
    axes[1].plot(x_axis, pred_field, label="U-FNO Prediction $\hat{u}(x)$", color='red', alpha=0.7, linewidth=2)
    axes[1].set_title(f"Sample {i}: Truth vs. Prediction", fontsize=14)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Absolute Error
    axes[2].plot(x_axis, error_field, color='purple', linewidth=2)
    axes[2].fill_between(x_axis, error_field, color='purple', alpha=0.2) # Shaded area under the curve
    axes[2].set_title(f"Sample {i}: Absolute Error", fontsize=14)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    
    # Save the figure
    save_path = os.path.join(OUTPUT_DIR, f'sample_{i:03d}.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig) 
    
    print(f"[{i+1}/{samples_to_plot}] Saved {save_path}")

print("\nAll done! Check the 'plots_1d' folder.")