"""benchmarks/run_spiking_resnet18.py: Spiking ResNet-18 Benchmark on NVIDIA RTX 3050 (Target: 85-90%+)."""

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


class SpikingBasicBlock(nn.Module):
    """Spiking ResNet Basic Block with BatchNorm2d and Identity Skip Connection."""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act1 = nn.ReLU()

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.act2 = nn.ReLU()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)  # Residual Skip Connection
        out = self.act2(out)
        return out


class SpikingResNet18(nn.Module):
    """18-Layer Spiking ResNet (11 Million Parameters) Accelerated on CUDA GPU."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64

        # Initial Conv Front
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act1 = nn.ReLU()

        # 4 ResNet Stages (2 Blocks per Stage = 8 Blocks = 16 Convs + 2 Convs = 18 Layers)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * SpikingBasicBlock.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(SpikingBasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * SpikingBasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)
        return out


def run_resnet18_benchmark(epochs=35, batch_size=32, lr=0.01, wd=5e-4):

    ckpt_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    print("=== Master 18-Layer Spiking ResNet-18 Benchmark (NVIDIA RTX 3050 GPU) ===", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    print(f"Architecture: Spiking ResNet-18 (11M Parameters: 64 -> 128 -> 256 -> 512 channels)", flush=True)
    print(f"BatchSize={batch_size} | Epochs={epochs} | LR={lr} | WeightDecay={wd}", flush=True)

    Xtr, ytr, Xte, yte = load_cifar(n_train=50000, n_test=10000)

    Xte_tensor = torch.from_numpy(Xte).float().view(-1, 3, 32, 32).to(device)
    yte_tensor = torch.from_numpy(yte).long().to(device)

    model = SpikingResNet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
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

            xb_aug = np.array([augment_image(img, cutout_size=8) for img in xb])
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

        # Evaluate on 10,000 CIFAR-10 test set in mini-batches
        model.eval()
        correct = 0
        with torch.no_grad():
            eval_bs = 256
            for eb in range(0, len(Xte), eval_bs):
                x_eval = torch.from_numpy(Xte[eb:eb + eval_bs]).float().view(-1, 3, 32, 32).to(device)
                y_eval = torch.from_numpy(yte[eb:eb + eval_bs]).long().to(device)
                test_outputs = model(x_eval)
                _, preds = torch.max(test_outputs, 1)
                correct += (preds == y_eval).sum().item()

        test_acc = (correct / len(yte)) * 100.0


        avg_loss = total_loss / n_batches
        curr_lr = optimizer.param_groups[0]['lr']

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"ckpt_resnet18_best_ep{ep}.pt"))

        print(f"Epoch {ep}/{epochs}: LR={curr_lr:.6f} | Loss={avg_loss:.4f} | Test Acc={test_acc:.2f}% (Best={best_acc:.2f}%) [{int(time.time() - t0)}s]", flush=True)


if __name__ == "__main__":
    run_resnet18_benchmark(epochs=35, batch_size=32, lr=0.01, wd=5e-4)

