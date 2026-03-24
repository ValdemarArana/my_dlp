#!/bin/bash
#SBATCH --job-name=fno_1d_sweep
#SBATCH --partition=gpushort         
#SBATCH --gpus-per-node=1            
#SBATCH --time=02:00:00              
#SBATCH --cpus-per-task=4            
#SBATCH --mem=16G
#SBATCH --array=1-12%2               # 12 combinations total, max 2 running at once
#SBATCH --output=logs/1d_sweep/fno_1d_sweep_%a.out 
#SBATCH --open-mode=truncate         

# 1. Initialize Conda 
source /cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh

# 2. Activate your modern environment 
conda activate torch_new_env

# 3. Move to your project directory
cd "$SLURM_SUBMIT_DIR"

# 4. Create necessary folders
mkdir -p logs sweep_results

# 5. Run the python script
python -u src/train_fno_1d_sweep.py