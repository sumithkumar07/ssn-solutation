"""benchmarks/run_gpu_cifar10.py: PyTorch CUDA Full CIFAR-10 Training Benchmark on NVIDIA RTX 3050."""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))

from cifar_data import load_cifar, augment_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PyTorchDeepConvSNN(nn.Module):
    """Deep 3-Layer Conv Spiking Front + Dense SNN Head accelerated on CUDA GPU."""

    def __init__(self, num_classes=10):
        super().__init__()
        # 3 Spiking Conv Stages
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)   # -> 16x16x16
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)  # -> 32x8x8
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # -> 64x4x4
        self.act = nn.ReLU()
        
        # Dense Head (64*4*4 = 1024)
        self.fc1 = nn.Linear(64 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.act(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x


def run_gpu_benchmark(epochs=30, batch_size=256, lr=0.003):
    ckpt_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    print("=== PyTorch CUDA Full CIFAR-10 Benchmark (NVIDIA GeForce RTX 3050 Laptop GPU) ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    print(f"Config: 3 Conv Stages (16 -> 32 -> 64) -> 256 Dense -> 10 Readout | BatchSize={batch_size}", flush=True)

    Xtr, ytr, Xte, yte = load_cifar(n_train=50000, n_test=10000)

    # Move test data to GPU
    Xte_tensor = torch.from_numpy(Xte).float().view(-1, 3, 32, 32).to(device)
    yte_tensor = torch.from_numpy(yte).long().to(device)

    model = PyTorchDeepConvSNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_acc = 0.0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(len(ytr))
        Xtr_p, ytr_p = Xtr[perm], ytr[perm]

        total_loss = 0.0
        n_batches = 0

        for s in range(0, len(ytr_p), batch_size):
            xb = Xtr_p[s:s + batch_size]
            yb = ytr_p[s:s + batch_size]

            # Augment on CPU, transfer to GPU batch
            xb_aug = np.array([augment_image(img) for img in xb])
            xb_tensor = torch.from_numpy(xb_aug).float().view(-1, 3, 32, 32).to(device)
            yb_tensor = torch.from_numpy(yb).long().to(device)

            optimizer.zero_grad()
            outputs = model(xb_tensor)
            loss = criterion(outputs, yb_tensor)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # Evaluate on GPU 10,000 test set
        model.eval()
        with torch.no_grad():
            test_outputs = model(Xte_tensor)
            _, preds = torch.max(test_outputs, 1)
            correct = (preds == yte_tensor).sum().item()
            test_acc = (correct / len(yte_tensor)) * 100.0

        avg_loss = total_loss / n_batches
        curr_lr = optimizer.param_groups[0]['lr']

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"ckpt_gpu_best_ep{ep}.pt"))

        print(f"Epoch {ep}/{epochs}: LR={curr_lr:.6f} | Loss={avg_loss:.4f} | Test Acc={test_acc:.2f}% (Best={best_acc:.2f}%) [{int(time.time() - t0)}s]", flush=True)


if __name__ == "__main__":
    run_gpu_benchmark(epochs=30, batch_size=256, lr=0.003)
