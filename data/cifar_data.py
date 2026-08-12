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


def augment_image(img_flat, p_flip=0.5, pad=4, cutout_size=8):
    """Apply random horizontal flip, random crop, and Cutout to flat 3072 CIFAR image."""
    img = img_flat.reshape(3, 32, 32)
    # Random horizontal flip
    if np.random.rand() < p_flip:
        img = img[:, :, ::-1]
    # Random crop with zero padding
    if pad > 0:
        padded = np.pad(img, ((0, 0), (pad, pad), (pad, pad)), mode='constant', constant_values=0)
        r_off = np.random.randint(0, 2 * pad + 1)
        c_off = np.random.randint(0, 2 * pad + 1)
        img = padded[:, r_off:r_off + 32, c_off:c_off + 32]
    # Cutout / Random Erasing
    if cutout_size > 0 and np.random.rand() < 0.5:
        h, w = 32, 32
        cy = np.random.randint(0, h)
        cx = np.random.randint(0, w)
        y1 = np.clip(cy - cutout_size // 2, 0, h)
        y2 = np.clip(cy + cutout_size // 2, 0, h)
        x1 = np.clip(cx - cutout_size // 2, 0, w)
        x2 = np.clip(cx + cutout_size // 2, 0, w)
        img[:, y1:y2, x1:x2] = 0.0
    return img.ravel()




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
