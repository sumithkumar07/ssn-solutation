"""data/cifar_data.py: CIFAR-10 data loader with percentile normalization."""

import os
import pickle
import numpy as np


def _pct_normalize(x, p_lo=1.0, p_hi=99.0):
    lo = np.percentile(x, p_lo)
    hi = np.percentile(x, p_hi)
    if hi <= lo:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def load_cifar(n_train=50000, n_test=10000, smoke=False, power=2.0):
    """Load CIFAR-10 dataset."""
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "cifar-10-python", "cifar-10-batches-py"),
        os.path.join(os.path.dirname(__file__), "cifar-10-batches-py"),
        os.path.join(os.path.dirname(__file__), "..", "experiments", "cifar-10-batches-py"),
        "c:/Users/sumit/Downloads/research 6/data/cifar-10-python/cifar-10-batches-py",
        "c:/Users/sumit/Downloads/research 6/data/cifar-10-batches-py",
        "c:/Users/sumit/Downloads/research 6/experiments/cifar-10-batches-py",
    ]

    cifar_dir = None
    for p in possible_paths:
        if os.path.exists(p):
            cifar_dir = p
            break

    if not cifar_dir:
        raise FileNotFoundError(f"CIFAR-10 dataset not found in any of {possible_paths}")

    tr_x, tr_y = [], []
    for b in range(1, 6):
        fn = os.path.join(cifar_dir, f"data_batch_{b}")
        if os.path.exists(fn):
            with open(fn, "rb") as f:
                d = pickle.load(f, encoding="bytes")
                tr_x.append(d[b"data"])
                tr_y.extend(d[b"labels"])

    te_fn = os.path.join(cifar_dir, "test_batch")
    te_x, te_y = [], []
    if os.path.exists(te_fn):
        with open(te_fn, "rb") as f:
            d = pickle.load(f, encoding="bytes")
            te_x.append(d[b"data"])
            te_y.extend(d[b"labels"])

    if not tr_x or not te_x:
        raise FileNotFoundError(f"CIFAR-10 data batches not found at {cifar_dir}")

    Xtr = np.concatenate(tr_x, axis=0).astype(np.float64) / 255.0
    ytr = np.array(tr_y, dtype=np.int64)
    Xte = np.concatenate(te_x, axis=0).astype(np.float64) / 255.0
    yte = np.array(te_y, dtype=np.int64)

    # Normalize per sample
    Xtr = np.array([_pct_normalize(img) for img in Xtr])
    Xte = np.array([_pct_normalize(img) for img in Xte])

    if smoke:
        Xtr, ytr = Xtr[:128], ytr[:128]
        Xte, yte = Xte[:128], yte[:128]
    else:
        Xtr, ytr = Xtr[:n_train], ytr[:n_train]
        Xte, yte = Xte[:n_test], yte[:n_test]

    return Xtr, ytr, Xte, yte
