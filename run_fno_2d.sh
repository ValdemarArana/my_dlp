#!/bin/bash
#SBATCH --job-name=fno_2d_train
#SBATCH --partition=gpushort         
#SBATCH --gpus-per-node=1            
#SBATCH --time=01:00:00              
#SBATCH --cpus-per-task=4            
#SBATCH --mem=16G                    
#SBATCH --output=logs/fno_2d.out     
#SBATCH --open-mode=truncate         

# 1. Initialize Conda (RUG specific path)
source /cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh

# 2. Activate your modern environment 
conda activate torch_new_env

# 3. Move to your project directory
cd "$SLURM_SUBMIT_DIR"

# 4. Create logs folder if it doesn't exist
mkdir -p logs

# 5. Run the script unbuffered (-u) so logs update instantly
python -u src/fourier_2d.py