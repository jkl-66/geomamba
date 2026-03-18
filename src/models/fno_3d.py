import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(SpectralConv3d, self).__init__()

        """
        3D Fourier layer. It does FFT, linear transform, and Inverse FFT.    
        """

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 #Number of Fourier modes to multiply, at most floor(N/2) + 1
        self.modes2 = modes2
        self.modes3 = modes3

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul3d(self, input, weights):
        # (batch, in_channel, x,y,z ), (in_channel, out_channel, x,y,z) -> (batch, out_channel, x,y,z)
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        #Compute Fourier coeffcients up to factor of e^(- something constant)
        x = x.contiguous() 
        try:
            x_ft = torch.fft.rfftn(x, dim=[-3,-2,-1])
        except RuntimeError as e:
            # Fallback to CPU if CUFFT fails
            # print(f"CUFFT Error: {e}. Falling back to CPU FFT.")
            x_cpu = x.cpu()
            x_ft_cpu = torch.fft.rfftn(x_cpu, dim=[-3,-2,-1])
            x_ft = x_ft_cpu.to(x.device)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        
        # Corner 1
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        # Corner 2
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        # Corner 3
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        # Corner 4
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        #Return to physical space
        try:
            x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))
        except RuntimeError:
            out_ft_cpu = out_ft.cpu()
            x_cpu = torch.fft.irfftn(out_ft_cpu, s=(x.size(-3), x.size(-2), x.size(-1)))
            x = x_cpu.to(out_ft.device)
        return x

class FNO3d(nn.Module):
    def __init__(self, in_chans, modes1=12, modes2=12, modes3=12, width=32):
        super(FNO3d, self).__init__()

        """
        The overall network. It contains 4 layers of the Fourier layer.
        1. Lift the input to the desire channel dimension by self.fc0 .
        2. 4 layers of the integral operators u' = (W + K)(u).
            W defined by self.w; K defined by self.conv .
        3. Project from the channel space to the output space by self.fc1 and self.fc2 .
        
        input: the solution of the previous 10 timesteps + 3 locations (u(t-10, x, y), ..., u(t-1, x, y),  x, y, z)
        input shape: (batchsize, x=64, y=64, z=64, c=9)
        output: the solution of the next timestep
        output shape: (batchsize, x=64, y=64, z=64, c=5)
        """

        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.width = width
        self.padding = 6 # pad the domain if input is non-periodic
        
        # Input: 5 physical + 3 grid + 1 mask = 9
        # But we usually just lift in_chans
        self.fc0 = nn.Linear(in_chans, self.width)
        
        self.conv0 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv1 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv2 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv3 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        
        self.w0 = nn.Conv3d(self.width, self.width, 1)
        self.w1 = nn.Conv3d(self.width, self.width, 1)
        self.w2 = nn.Conv3d(self.width, self.width, 1)
        self.w3 = nn.Conv3d(self.width, self.width, 1)
        
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 5) # Output 5 channels: rho, u, v, w, p

    def forward(self, x, mask=None):
        # x: [B, C, D, H, W]
        # FNO usually expects [B, D, H, W, C] for Linear layers
        
        # Permute to [B, D, H, W, C]
        x = x.permute(0, 2, 3, 4, 1)
        
        # Grid/Mask handling? Assumed included in x
        
        x = self.fc0(x)
        x = x.permute(0, 4, 1, 2, 3) # [B, C, D, H, W]
        
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        x = x.permute(0, 2, 3, 4, 1) # [B, D, H, W, C]
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        
        x = x.permute(0, 4, 1, 2, 3) # [B, C, D, H, W]
        
        # Apply mask if provided
        if mask is not None:
             # Ensure mask matches
             if mask.shape != x.shape:
                 # Assume mask is [B, 1, D, H, W]
                 pass
             x = x * (1.0 - mask)
             
        return x
