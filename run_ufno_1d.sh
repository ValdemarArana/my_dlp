#!/bin/bash
#SBATCH --job-name=fno_1d_train
#SBATCH --partition=gpushort         # Matches your cluster's partition
#SBATCH --gpus-per-node=1            # Request 1 GPU
#SBATCH --time=00:20:00              # 1 hour max runtime for the short queue
#SBATCH --cpus-per-task=4            # 4 CPUs
#SBATCH --mem=16G                    # 16GB of RAM
#SBATCH --output=logs/ufno_1d.out      # Save print statements here

# 1. Initialize Conda (RUG specific path)
source /cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh

# 2. Activate your environment 
# (No more 'set' commands here to mess things up!)
conda activate torch_new_env

# 3. Move to your project directory
cd "$SLURM_SUBMIT_DIR"

# 4. Run the Python script
python -u src/train_ufno_1d.py
