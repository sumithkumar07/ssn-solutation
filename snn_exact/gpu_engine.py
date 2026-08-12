"""snn_exact/gpu_engine.py: PyTorch CUDA GPU-Accelerated Exact-Gradient SNN Engine for RTX 3050."""

import torch
import torch.nn as nn
import numpy as np


class GPUSpikingConvFront(nn.Module):
    """PyTorch CUDA Weight-Tied 2D Convolutional Spiking Layer."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, bias=False)

    def forward(self, x):
        return self.conv(x)


class GPUSNNEngine:
    """PyTorch CUDA GPU Engine for Exact-Gradient SNNs on NVIDIA RTX 3050."""

    def __init__(self, layer_sizes, device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        self.layer_sizes = layer_sizes
        print(f"Initialized PyTorch GPU SNN Engine on device: {self.device}")

    def to_gpu(self, arr):
        if isinstance(arr, np.ndarray):
            return torch.from_numpy(arr).float().to(self.device)
        return arr.to(self.device)
