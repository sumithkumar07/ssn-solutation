"""snn_exact/optimizers.py: Optimizers with multi-rate layer scaling for exact-gradient SNNs."""

import numpy as np


class Adam:
    def __init__(self, shapes, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8,
                 freeze=None, wd=0.0, out_lr_scale=1.0):
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.wd = float(wd)
        self.out_lr_scale = float(out_lr_scale)
        self.m = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.v = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.t = 0
        self.freeze = freeze

    def step(self, W, dL_dW, clip=None):
        self.t += 1
        a_t = self.lr * (np.sqrt(1.0 - self.beta2 ** self.t)
                         / (1.0 - self.beta1 ** self.t))
        for i in range(len(W)):
            g = dL_dW[i]
            if g is None:
                continue
            if self.wd > 0.0:
                g = g + self.wd * W[i]
            if clip is not None and clip > 0.0:
                g = np.clip(g, -clip, clip)
            if self.freeze is not None and self.freeze[i] is not None:
                g = np.where(self.freeze[i], 0.0, g)
            lr_scale = self.out_lr_scale if i == len(W) - 1 else 1.0
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            step = a_t * lr_scale * self.m[i] / (np.sqrt(self.v[i]) + self.eps)
            W[i] -= step


class SGDMomentum:
    def __init__(self, shapes, lr=0.1, momentum=0.9, freeze=None, wd=0.0,
                 out_lr_scale=1.0):
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.wd = float(wd)
        self.out_lr_scale = float(out_lr_scale)
        self.v = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.freeze = freeze

    def step(self, W, dL_dW, clip=None):
        for i in range(len(W)):
            g = dL_dW[i]
            if g is None:
                continue
            if self.wd > 0.0:
                g = g + self.wd * W[i]
            if clip is not None and clip > 0.0:
                g = np.clip(g, -clip, clip)
            if self.freeze is not None and self.freeze[i] is not None:
                g = np.where(self.freeze[i], 0.0, g)
            lr_scale = self.out_lr_scale if i == len(W) - 1 else 1.0
            self.v[i] = self.momentum * self.v[i] + lr_scale * self.lr * g
            W[i] -= self.v[i]


class CosineAnnealingLR:
    """Cosine Annealing Learning Rate Scheduler."""

    def __init__(self, optimizer, T_max, eta_min=0.0001):
        self.optimizer = optimizer
        self.T_max = float(T_max)
        self.eta_min = float(eta_min)
        self.base_lr = float(optimizer.lr)
        self.epoch = 0

    def step(self):
        self.epoch += 1
        new_lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
            1.0 + np.cos(np.pi * min(self.epoch, self.T_max) / self.T_max)
        )
        self.optimizer.lr = float(new_lr)
        return new_lr

