import os
import json
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.io

import operator
from functools import reduce
from functools import partial
from timeit import default_timer
from utilities3 import *

torch.manual_seed(0)
np.random.seed(0)

# ---------------------------------------------------------
# 1. DEFINE HYPERPARAMETER GRID
# ---------------------------------------------------------
# Add or remove numbers here to test different setups!
param_grid = {
    'modes': [8, 16, 24],          
    'width': [32, 64],
    'learning_rate': [0.0005, 0.001, 0.0015],
    'weight_decay': [1e-4]
}

# Automatically calculate all combinations
keys, values = zip(*param_grid.items())
all_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
total_jobs = len(all_combinations)

print(f"Total parameter combinations to test: {total_jobs}")

# Get the Slurm ID to pick THIS job's parameters
slurm_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 1))
task_index = slurm_id - 1 

if task_index >= total_jobs:
    print(f"Task ID {slurm_id} exceeds total combinations ({total_jobs}). Exiting.")
    exit(0)

my_params = all_combinations[task_index]
print(f"--- GPU Task {slurm_id} running with: {my_params} ---")

################################################################
#  1d fourier layer (Kept exactly as you wrote it)
################################################################
def compl_mul1d(a, b):
    op = partial(torch.einsum, "bix,iox->box")
    return torch.stack([
        op(a[..., 0], b[..., 0]) - op(a[..., 1], b[..., 1]),
        op(a[..., 1], b[..., 0]) + op(a[..., 0], b[..., 1])
    ], dim=-1)

class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1):
        super(SpectralConv1d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.scale = (1 / (in_channels*out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, 2))

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.view_as_real(torch.fft.rfft(x, norm='ortho'))
        out_ft = torch.zeros(batchsize, self.in_channels, x.size(-1)//2 + 1, 2, device=x.device)
        out_ft[:, :, :self.modes1] = compl_mul1d(x_ft[:, :, :self.modes1], self.weights1)
        x = torch.fft.irfft(torch.view_as_complex(out_ft), n=x.size(-1), norm='ortho')
        return x

class SimpleBlock1d(nn.Module):
    def __init__(self, modes, width):
        super(SimpleBlock1d, self).__init__()
        self.modes1 = modes
        self.width = width
        self.fc0 = nn.Linear(2, self.width)
        self.conv0 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv2 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv3 = SpectralConv1d(self.width, self.width, self.modes1)
        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)
        self.bn0 = torch.nn.BatchNorm1d(self.width)
        self.bn1 = torch.nn.BatchNorm1d(self.width)
        self.bn2 = torch.nn.BatchNorm1d(self.width)
        self.bn3 = torch.nn.BatchNorm1d(self.width)
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.fc0(x)
        x = x.permute(0, 2, 1)
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = self.bn0(x1 + x2)
        x = F.relu(x)
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = self.bn1(x1 + x2)
        x = F.relu(x)
        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = self.bn2(x1 + x2)
        x = F.relu(x)
        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = self.bn3(x1 + x2)
        x = x.permute(0, 2, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x

class Net1d(nn.Module):
    def __init__(self, modes, width):
        super(Net1d, self).__init__()
        self.conv1 = SimpleBlock1d(modes, width)

    def forward(self, x):
        x = self.conv1(x)
        return x.squeeze()

    def count_params(self):
        c = 0
        for p in self.parameters():
            c += reduce(operator.mul, list(p.size()))
        return c

################################################################
# configurations (Fixed params for the sweep)
################################################################
ntrain = 1000
ntest = 100
sub = 1 
batch_size = 20
epochs = 200
step_size = 100
gamma = 0.5

# Extract parameters from our grid dictionary
modes = my_params['modes']
width = my_params['width']
learning_rate = my_params['learning_rate']
weight_decay = my_params['weight_decay']

################################################################
# read data
################################################################
print('Load data start')
dataloader = MatReader('/scratch/s6576796/dlp_data/burgers_data_R10.mat')
x_data = dataloader.read_field('a')[:,::sub]
y_data = dataloader.read_field('u')[:,::sub]
print('Finished load data')

s = x_data.shape[1]
x_train = x_data[:ntrain,:]
y_train = y_data[:ntrain,:]
x_test = x_data[-ntest:,:]
y_test = y_data[-ntest:,:]

grid = np.linspace(0, 2*np.pi, s).reshape(1, s, 1)
grid = torch.tensor(grid, dtype=torch.float)
x_train = torch.cat([x_train.reshape(ntrain,s,1), grid.repeat(ntrain,1,1)], dim=2)
x_test = torch.cat([x_test.reshape(ntest,s,1), grid.repeat(ntest,1,1)], dim=2)

train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)

# model
model = Net1d(modes, width).cuda()
print(f"Model parameters: {model.count_params()}")

################################################################
# training and evaluation
################################################################
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
myloss = LpLoss(size_average=False)

# NEW: Create lists to store the learning curves
history_train_error = []
history_test_error = []

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0
    train_l2 = 0
    for x, y in train_loader:
        x, y = x.cuda(), y.cuda()

        optimizer.zero_grad()
        out = model(x)

        mse = F.mse_loss(out, y, reduction='mean')
        l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1))
        l2.backward()

        optimizer.step()
        train_mse += mse.item()
        train_l2 += l2.item()

    scheduler.step()
    model.eval()
    test_l2 = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.cuda(), y.cuda()
            out = model(x)
            test_l2 += myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()

    train_mse /= len(train_loader)
    train_l2 /= ntrain
    test_l2 /= ntest
    
    # NEW: Save the error for this epoch to our lists
    history_train_error.append(train_l2)
    history_test_error.append(test_l2)

    t2 = default_timer()
    if ep % 10 == 0 or ep == epochs - 1:
        print(f"Epoch {ep} | Time: {t2-t1:.2f}s | Train Error: {train_l2:.4f} | Test Error: {test_l2:.4f}")

################################################################
# Save Results safely for the Grid Search
################################################################
print('Finished training model. Saving final metrics...')
os.makedirs("sweep_results", exist_ok=True)

result_data = {
    "task_id": slurm_id,
    "parameters": my_params,
    "final_train_error": train_l2,
    "final_test_error": test_l2,
    "total_model_params": model.count_params(),
    "learning_curve_train": history_train_error,  # <--- NEW
    "learning_curve_test": history_test_error     # <--- NEW
}

save_path = f"sweep_results/1d_sweep_task_{slurm_id}.json"
with open(save_path, "w") as f:
    json.dump(result_data, f, indent=4)

print(f"Successfully saved metrics to {save_path}")