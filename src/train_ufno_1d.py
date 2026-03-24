import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import matplotlib.pyplot as plt
import scipy.io

import operator
from functools import reduce
from functools import partial
from timeit import default_timer
from utilities3 import *

torch.manual_seed(0)
np.random.seed(0)

#Complex multiplication
def compl_mul1d(a, b):
    # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
    op = partial(torch.einsum, "bix,iox->box")
    return torch.stack([
        op(a[..., 0], b[..., 0]) - op(a[..., 1], b[..., 1]),
        op(a[..., 1], b[..., 0]) + op(a[..., 0], b[..., 1])
    ], dim=-1)


################################################################
#  1d U-Net Path (NEW for U-FNO)
################################################################
class MiniUNet1d(nn.Module):
    """
    A lightweight 1D U-Net to run in parallel with the Spectral Convolution.
    Captures high-frequency, local spatial features.
    """
    def __init__(self, channels):
        super(MiniUNet1d, self).__init__()
        # Downsampling path
        self.inc = nn.Conv1d(channels, channels // 2, kernel_size=3, padding=1)
        self.down_conv = nn.Conv1d(channels // 2, channels // 2, kernel_size=3, padding=1)
        
        # Upsampling path
        self.up_conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.GELU()

    def forward(self, x):
        # x shape: (batch, channels, spatial_dim)
        
        # Down
        x1 = self.act(self.inc(x))
        x_pool = F.max_pool1d(x1, 2)
        
        # Bottleneck
        x2 = self.act(self.down_conv(x_pool))
        
        # Up (using interpolate to guarantee exact size match regardless of grid size)
        x_up = F.interpolate(x2, size=x.size(-1), mode='linear', align_corners=False)
        
        # Concat skip connection
        x_cat = torch.cat([x_up, x1], dim=1) # (channels//2) + (channels//2) = channels
        
        # Final Convolution
        out = self.up_conv(x_cat)
        return out


################################################################
#  1d fourier layer
################################################################
class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1):
        super(SpectralConv1d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  #Number of Fourier modes to multiply, at most floor(N/2) + 1

        self.scale = (1 / (in_channels*out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, 2))

    def forward(self, x):
        batchsize = x.shape[0]
        #Compute Fourier coeffcients up to factor of e^(- something constant)
        x_ft = torch.view_as_real(torch.fft.rfft(x, norm='ortho'))

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.in_channels, x.size(-1)//2 + 1, 2, device=x.device)
        out_ft[:, :, :self.modes1] = compl_mul1d(x_ft[:, :, :self.modes1], self.weights1)

        #Return to physical space
        x = torch.fft.irfft(torch.view_as_complex(out_ft), n=x.size(-1), norm='ortho')
        return x

class SimpleBlock1d(nn.Module):
    def __init__(self, modes, width):
        super(SimpleBlock1d, self).__init__()

        self.modes1 = modes
        self.width = width
        self.fc0 = nn.Linear(2, self.width)

        # Standard Spectral Convolutions
        self.conv0 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv2 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv3 = SpectralConv1d(self.width, self.width, self.modes1)
        
        # Standard Linear Skip Connections
        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)
        
        # U-Net Skip Connections (NEW for U-FNO)
        self.unet0 = MiniUNet1d(self.width)
        self.unet1 = MiniUNet1d(self.width)
        self.unet2 = MiniUNet1d(self.width)
        self.unet3 = MiniUNet1d(self.width)

        self.bn0 = torch.nn.BatchNorm1d(self.width)
        self.bn1 = torch.nn.BatchNorm1d(self.width)
        self.bn2 = torch.nn.BatchNorm1d(self.width)
        self.bn3 = torch.nn.BatchNorm1d(self.width)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.fc0(x)
        x = x.permute(0, 2, 1)

        # Layer 0: FNO + Linear + UNet
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x3 = self.unet0(x)
        x = self.bn0(x1 + x2 + x3)
        x = F.relu(x)
        
        # Layer 1: FNO + Linear + UNet
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x3 = self.unet1(x)
        x = self.bn1(x1 + x2 + x3)
        x = F.relu(x)
        
        # Layer 2: FNO + Linear + UNet
        x1 = self.conv2(x)
        x2 = self.w2(x)
        x3 = self.unet2(x)
        x = self.bn2(x1 + x2 + x3)
        x = F.relu(x)
        
        # Layer 3: FNO + Linear + UNet
        x1 = self.conv3(x)
        x2 = self.w3(x)
        x3 = self.unet3(x)
        x = self.bn3(x1 + x2 + x3)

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
#  configurations
################################################################
ntrain = 1000
ntest = 100

sub = 1 #subsampling rate

batch_size = 20
learning_rate = 0.001

epochs = 100
step_size = 100
gamma = 0.5

modes = 16
width = 64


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

# cat the locations information
grid = np.linspace(0, 2*np.pi, s).reshape(1, s, 1)
grid = torch.tensor(grid, dtype=torch.float)
x_train = torch.cat([x_train.reshape(ntrain,s,1), grid.repeat(ntrain,1,1)], dim=2)
x_test = torch.cat([x_test.reshape(ntest,s,1), grid.repeat(ntest,1,1)], dim=2)

#train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
#test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)

# 1. Create a fixed, deterministic shuffling array
fixed_rng = np.random.default_rng(seed=42)
shuffle_indices = fixed_rng.permutation(ntrain)

# 2. Apply the shuffle to the training tensors directly
x_train_shuffled = x_train[shuffle_indices]
y_train_shuffled = y_train[shuffle_indices]

# 3. Load the data, but set shuffle=False for the train_loader
train_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x_train_shuffled, y_train_shuffled), 
    batch_size=batch_size, 
    shuffle=False # <--- Crucial change!
)

test_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x_test, y_test), 
    batch_size=batch_size, 
    shuffle=False
)
print('Finished loading data')

# model
model = Net1d(modes, width).cuda()
print("Model Parameter Count:", model.count_params())


################################################################
# training and evaluation
################################################################
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)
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

    t2 = default_timer()
    print(ep, t2-t1, train_mse, train_l2, test_l2)

torch.save(model, 'model/ns_ufno_burgers_8192')

print('Finished training of model')

pred = torch.zeros(y_test.shape)
index = 0
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1, shuffle=False)
with torch.no_grad():
    for x, y in test_loader:
        test_l2 = 0
        x, y = x.cuda(), y.cuda()

        out = model(x)
        pred[index] = out

        test_l2 += myloss(out.view(1, -1), y.view(1, -1)).item()
        print(index, test_l2)
        index = index + 1
print('Saving predicitions to matrix')
scipy.io.savemat('pred/burger_ufno_test.mat', mdict={'pred': pred.cpu().numpy()})
print('Finished')

################################################################
# Save ALL predictions for local visualization
################################################################
print("Saving ALL 1D predictions for visualization...")
model.eval()

all_inputs = []
all_trues = []
all_preds = []

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.cuda(), y.cuda()
        
        # Run the model
        out = model(x)
        
        # Append this batch's data to our lists
        all_inputs.append(x.cpu().numpy())
        all_trues.append(y.cpu().numpy())
        all_preds.append(out.cpu().numpy())

# Concatenate all the individual batches into full arrays
full_inputs = np.concatenate(all_inputs, axis=0)
full_trues = np.concatenate(all_trues, axis=0)
full_preds = np.concatenate(all_preds, axis=0)

# Save to a Numpy zip file
np.savez('ufno_1d_predictions.npz', 
         input_coeff=full_inputs, 
         true_sol=full_trues, 
         pred_sol=full_preds)
    
print(f"Successfully saved {full_inputs.shape[0]} samples to 'ufno_1d_predictions.npz'")