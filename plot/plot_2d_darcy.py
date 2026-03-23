import numpy as np
import matplotlib.pyplot as plt
import os

################################################################
# Configuration
################################################################
DATA_FILE = 'fno_predictions.npz'
OUTPUT_DIR = 'plots'
NUM_SAMPLES_TO_PLOT = 5  # Change this to 10, 20, etc.

################################################################
# Processing
################################################################
# 1. Create a clean folder to store all the images
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Load the data
print(f"Loading data from {DATA_FILE}...")
data = np.load(DATA_FILE)
inputs = data['input_coeff']
trues = data['true_sol']
preds = data['pred_sol']

# 3. Dynamically check limits so the script never crashes
max_samples = inputs.shape[0]
samples_to_plot = min(NUM_SAMPLES_TO_PLOT, max_samples)
spatial_res_x = inputs.shape[1]
spatial_res_y = inputs.shape[2]

print(f"Data Resolution: {spatial_res_x}x{spatial_res_y}")
print(f"Generating plots for {samples_to_plot} samples...")

# 4. Loop through and plot each sample
for i in range(samples_to_plot):
    
    # Extract the fields for this specific sample
    input_field = inputs[i, :, :, 0] 
    true_field = trues[i]
    pred_field = preds[i]
    error_field = np.abs(true_field - pred_field)

    # Set up the Matplotlib figure
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    colormap = 'jet' 

    # Plot 1: Input Coefficient
    im0 = axes[0].imshow(input_field, cmap=colormap)
    axes[0].set_title(f"Sample {i}: Input $a(x)$", fontsize=14)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Plot 2: Ground Truth
    im1 = axes[1].imshow(true_field, cmap=colormap)
    axes[1].set_title(f"Sample {i}: Ground Truth $u(x)$", fontsize=14)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Plot 3: Model Prediction
    im2 = axes[2].imshow(pred_field, cmap=colormap)
    axes[2].set_title(f"Sample {i}: FNO Prediction $\hat{{u}}(x)$", fontsize=14)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # Plot 4: Absolute Error
    im3 = axes[3].imshow(error_field, cmap='magma') 
    axes[3].set_title(f"Sample {i}: Absolute Error", fontsize=14)
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    # Clean up axes so it looks like a professional paper
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    
    # 5. Save the figure as a high-res PNG instead of showing a pop-up
    save_path = os.path.join(OUTPUT_DIR, f'sample_{i:03d}.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    
    # Close the figure to free up your laptop's memory
    plt.close(fig) 
    
    print(f"[{i+1}/{samples_to_plot}] Saved {save_path}")

print("\nAll done! Check the 'plots' folder.")