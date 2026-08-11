"""benchmarks/run_binary_cifar.py: Binary CIFAR-10 Benchmark (Airplane vs Automobile)."""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments"))

from cifar_data import load_cifar
from snn_exact import (FastMSNN, SGDMomentum, build_conv_w, encode, tie_grad,
                       untie_grad)

PIX = 3072


def run_binary_benchmark(use_conv=True):
    print(f"=== Running Binary CIFAR-10 Benchmark (Airplane vs Automobile) [Conv={use_conv}] ===")
    Xtr, ytr, Xte, yte = load_cifar(n_train=10000, n_test=2000, power=2.0)
    mask_tr = (ytr == 0) | (ytr == 1)
    mask_te = (yte == 0) | (yte == 1)
    Xtr, ytr = Xtr[mask_tr], ytr[mask_tr]
    Xte, yte = Xte[mask_te], yte[mask_te]

    if use_conv:
        F, K, S = 16, 3, 2
        P = ((32 - K) // S + 1) ** 2
        n_conv = F * P
        sizes = [PIX, n_conv, 256, 2]
    else:
        sizes = [PIX, 256, 2]

    net = FastMSNN(sizes, tau_m=15.0, tau_s=4.0, theta=1.0, t_max=30.0,
                   w_scale=0.2, seed=0, bias=True, bias_init=2.0)
    net.W[-1][:, 1:] *= 0.001

    meta = None
    if use_conv:
        rng = np.random.default_rng(0)
        filters = rng.standard_normal((F, 3 * K * K)) * 0.1
        conv_bias = np.zeros(F)
        W0, rows_f, rows_p, cols = build_conv_w(filters, conv_bias, K, S)
        net.W[0] = W0
        meta = dict(rows_f=rows_f, rows_p=rows_p, cols=cols)

    freeze = [np.zeros(w.shape, dtype=bool) for w in net.W]
    for fz in freeze:
        fz[:, 0] = True

    opt = SGDMomentum([w.shape for w in net.W], lr=10.0, freeze=freeze, out_lr_scale=0.0003)
    target_activity = 2.0
    homeostasis_lr = 0.05

    print(f"Training for 10 epochs (Train: {len(ytr)}, Test: {len(yte)})...")
    for ep in range(10):
        t0 = time.time()
        perm = np.random.permutation(len(ytr))
        Xtr_p, ytr_p = Xtr[perm], ytr[perm]

        for s in range(0, len(ytr_p), 64):
            xb, yb = Xtr_p[s:s + 64], ytr_p[s:s + 64]
            grads = [np.zeros_like(w) for w in net.W]
            used = 0
            batch_spikes = [np.zeros(b) for b in net.sizes[1:]]

            for xi, yi in zip(xb, yb):
                sp = net.forward(encode(xi, thr=0.92), max_hidden_spikes=4)
                for l_idx in range(1, len(sp)):
                    batch_spikes[l_idx - 1] += np.array([len(a) for a in sp[l_idx]], dtype=np.float64)
                vals = net.readout_voltage(sp, T=30.0)
                l, dL_du, skip = net.loss_and_grad_ce_voltage(vals, yi, nu=5.0)
                if skip:
                    continue
                g = net.backward(sp, dL_du, readout="voltage", readout_T=30.0)
                for i in range(len(grads)):
                    grads[i] += g[i]
                used += 1

            if used > 0:
                for i in range(len(grads)):
                    grads[i] /= used
                if use_conv:
                    gf, gb = tie_grad(grads[0], meta["rows_f"], meta["rows_p"], meta["cols"])
                    grads[0] = untie_grad(gf, gb, meta["rows_f"], meta["rows_p"], meta["cols"], n_in=grads[0].shape[1]) * 0.001
                opt.step(net.W, grads, clip=5.0)

                for l_idx in range(net.n_layers - 1):
                    avg_act = (batch_spikes[l_idx] / used).mean()
                    net.theta[l_idx] = np.clip(net.theta[l_idx] + homeostasis_lr * (avg_act - target_activity), 0.1, 1000.0)

        # Test evaluation
        correct = 0
        for xi, yi in zip(Xte, yte):
            sp = net.forward(encode(xi, thr=0.92), max_hidden_spikes=4)
            vals = net.readout_voltage(sp, T=30.0)
            if int(np.argmax(vals)) == yi:
                correct += 1
        test_acc = correct / len(yte)
        print(f"Epoch {ep + 1}/10: Test Accuracy = {test_acc * 100:.2f}% [{int(time.time() - t0)}s]")


if __name__ == "__main__":
    run_binary_benchmark(use_conv=True)
