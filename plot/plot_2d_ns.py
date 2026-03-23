import numpy as np
import matplotlib.pyplot as plt
import os

################################################################
# Configuration
################################################################
DATA_FILE = 'fno_ns_predictions.npz'
OUTPUT_DIR = 'plots_ns'
NUM_SAMPLES_TO_PLOT = 5  # How many different fluid simulations to plot

################################################################
# Processing
################################################################
# 1. Create a clean folder
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Load the data
print(f"Loading data from {DATA_FILE}...")
data = np.load(DATA_FILE)
trues = data['true_sol']
preds = data['pred_sol']

# Fix the batch dimension if PyTorch squeezed it!
if trues.ndim == 3:
    trues = np.expand_dims(trues, axis=0)
    preds = np.expand_dims(preds, axis=0)

# Check dimensions (Batch, Spatial_X, Spatial_Y, Time)
num_samples = min(NUM_SAMPLES_TO_PLOT, trues.shape[0])
total_timesteps = trues.shape[-1]

print(f"Loaded {trues.shape[0]} samples with {total_timesteps} timesteps each.")

# 3. Pick 4 specific timesteps to plot (e.g., 1/4, 2/4, 3/4, and the very end)
t_steps = [
    int(total_timesteps * 0.25) - 1,
    int(total_timesteps * 0.50) - 1,
    int(total_timesteps * 0.75) - 1,
    total_timesteps - 1
]

print(f"Generating plots for {num_samples} samples at timesteps: {t_steps}...")

# 4. Loop through the samples and plot
for i in range(num_samples):
    
    # Extract the true and predicted fluid states for this sample
    true_fluid = trues[i]
    pred_fluid = preds[i]

    # Create a 2x4 grid of subplots (Row 1: True, Row 2: Pred)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    colormap = 'jet' # The classic fluid dynamics colormap
    
    # Find the global min and max so the colors stay consistent across all frames
    vmin = np.min(true_fluid)
    vmax = np.max(true_fluid)

    for col_idx, t in enumerate(t_steps):
        
        # --- Top Row: Ground Truth ---
        ax_true = axes[0, col_idx]
        im_true = ax_true.imshow(true_fluid[:, :, t], cmap=colormap, vmin=vmin, vmax=vmax)
        ax_true.set_title(f"True ($t={t+1}$)", fontsize=16)
        ax_true.set_xticks([])
        ax_true.set_yticks([])
        
        # --- Bottom Row: Prediction ---
        ax_pred = axes[1, col_idx]
        im_pred = ax_pred.imshow(pred_fluid[:, :, t], cmap=colormap, vmin=vmin, vmax=vmax)
        ax_pred.set_title(f"Pred ($t={t+1}$)", fontsize=16)
        ax_pred.set_xticks([])
        ax_pred.set_yticks([])

    plt.tight_layout()
    
    # Save the figure
    save_path = os.path.join(OUTPUT_DIR, f'ns_sample_{i:03d}.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig) 
    
    print(f"[{i+1}/{num_samples}] Saved {save_path}")

print("\nAll done! Click the images in the 'plots_ns' folder in VS Code to view them.")