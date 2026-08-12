"""snn_exact/engine.py: Numba-compiled exact event-based Spiking Neural Network simulator engine.

Exact event-based derivatives based on implicit function differentiation of spike crossing times under subtractive reset.
"""

import math
import numpy as np
from numba import njit


@njit(cache=True)
def forward_layer(W, t_ev, col_ev, bias_t, t_max, dt, tm, ts, kp, th,
                  max_spikes, alloc):
    """All firing times of one layer, exact root-find, grid-bracket + Newton."""
    n_cur = W.shape[0]
    n_ev = t_ev.shape[0]
    n_full = n_ev + 1
    tf = np.empty(n_full)
    cf = np.empty(n_full, dtype=np.int64)
    for i in range(n_ev):
        tf[i + 1] = t_ev[i]
        cf[i + 1] = col_ev[i]
    tf[0] = bias_t
    cf[0] = 0
    for i in range(1, n_full):          # insertion sort
        key_t = tf[i]
        key_c = cf[i]
        j = i - 1
        while j >= 0 and tf[j] > key_t:
            tf[j + 1] = tf[j]
            cf[j + 1] = cf[j]
            j -= 1
        tf[j + 1] = key_t
        cf[j + 1] = key_c

    e1 = np.exp(tf / tm)
    e2 = np.exp(tf / ts)
    C1 = np.zeros(n_cur)
    C2 = np.zeros(n_cur)
    L = th.copy()
    cnt = np.zeros(n_cur, dtype=np.int64)
    spike_t = np.zeros(alloc)
    spike_i = np.zeros(alloc, dtype=np.int64)
    spike_up = np.zeros(alloc)
    n_sp = 0
    A_prev = np.zeros(n_cur)
    peak_A = np.zeros(n_cur)
    peak_t = np.zeros(n_cur)
    grid_n = int(t_max / dt) + 1
    ev_ptr = 0
    for k in range(1, grid_n):
        tk = k * dt
        C1b = C1.copy()
        C2b = C2.copy()
        lo = ev_ptr
        while ev_ptr < n_full and tf[ev_ptr] <= tk:
            e = ev_ptr
            ce = cf[e]
            e1e = e1[e]
            e2e = e2[e]
            for j in range(n_cur):
                wj = W[j, ce]
                C1[j] += wj * e1e
                C2[j] += wj * e2e
            ev_ptr += 1
        em = np.exp(-tk / tm)
        es = np.exp(-tk / ts)
        A = np.zeros(n_cur)
        for j in range(n_cur):
            A[j] = (C1[j] * em - C2[j] * es) / kp
            if A[j] > peak_A[j]:
                peak_A[j] = A[j]
                peak_t[j] = tk
        tlo = np.full(n_cur, tk - dt)
        Alo = A_prev.copy()
        while True:
            any_cross = False
            for j in range(n_cur):
                if Alo[j] < L[j] and A[j] >= L[j]:
                    any_cross = True
                    break
            if not any_cross:
                break
            for j in range(n_cur):
                if not (Alo[j] < L[j] and A[j] >= L[j]):
                    continue
                a_lo = tlo[j]
                b_hi = tk
                Lci = L[j]
                m = 0.5 * (a_lo + b_hi)
                for _ in range(15):
                    e_m = np.exp(-m / tm)
                    e_s = np.exp(-m / ts)
                    Av = (C1b[j] * e_m - C2b[j] * e_s) / kp
                    Apv = (C1b[j] * e_m * (-1.0 / tm)
                           - C2b[j] * e_s * (-1.0 / ts)) / kp
                    for e in range(lo, ev_ptr):
                        te = tf[e]
                        if m >= te:
                            d = m - te
                            d_m = np.exp(-d / tm)
                            d_s = np.exp(-d / ts)
                            Kv = (d_m - d_s) / kp
                            Kdv = (-(1.0 / tm) * d_m
                                   + (1.0 / ts) * d_s) / kp
                            wj = W[j, cf[e]]
                            Av += wj * Kv
                            Apv += wj * Kdv
                    step = (Av - Lci) / max(abs(Apv), 1e-12)
                    m = m - step
                    m = min(max(m, a_lo + 1e-12), b_hi - 1e-12)
                    if abs(Av - Lci) < 1e-13:
                        break
                tau = m
                e_m = np.exp(-tau / tm)
                e_s = np.exp(-tau / ts)
                Apv = (C1b[j] * e_m * (-1.0 / tm)
                       - C2b[j] * e_s * (-1.0 / ts)) / kp
                for e in range(lo, ev_ptr):
                    te = tf[e]
                    if tau >= te:
                        d = tau - te
                        d_m = np.exp(-d / tm)
                        d_s = np.exp(-d / ts)
                        Kdv = (-(1.0 / tm) * d_m
                               + (1.0 / ts) * d_s) / kp
                        Apv += W[j, cf[e]] * Kdv
                if n_sp >= alloc:
                    new_alloc = alloc * 2
                    nt = np.zeros(new_alloc)
                    ni = np.zeros(new_alloc, dtype=np.int64)
                    nu = np.zeros(new_alloc)
                    for m in range(n_sp):
                        nt[m] = spike_t[m]
                        ni[m] = spike_i[m]
                        nu[m] = spike_up[m]
                    spike_t = nt
                    spike_i = ni
                    spike_up = nu
                    alloc = new_alloc
                spike_t[n_sp] = tau
                spike_i[n_sp] = j
                spike_up[n_sp] = Apv
                n_sp += 1
                cnt[j] += 1
                oldL = L[j]
                L[j] = oldL + th[j]
                if max_spikes >= 0 and cnt[j] >= max_spikes:
                    L[j] = np.inf
                tlo[j] = tau
                Alo[j] = oldL
        A_prev = A
    return spike_t[:n_sp], spike_i[:n_sp], spike_up[:n_sp], peak_A, peak_t, cnt


@njit(cache=True)
def revival_layer(W, t_ev, col_ev, bias_t, peak_A, peak_t, theta, cnt,
                  alpha, T, tm, ts, kp):
    """Revival channel: rescue signal for neurons that never fired.

    A silent neuron has no event gradient (death attractor). For each neuron
    with zero spikes we nudge its input weights toward raising its peak drive
    A_peak to threshold, weighted by a smooth sigmoid of the distance
    (A_peak - theta). The sigmoid derivative bounds the push and anneals with T.
    """
    n_cur = W.shape[0]
    n_ev = t_ev.shape[0]
    grad = np.zeros_like(W)
    for i in range(n_cur):
        if cnt[i] > 0:
            continue
        u = peak_A[i] - theta[i]
        if u >= 0.0:
            continue
        s = 1.0 / (1.0 + np.exp(-u / T))
        ds = s * (1.0 - s) / T
        if ds <= 0.0:
            continue
        tp = peak_t[i]
        db = tp - bias_t
        if db > 0.0:
            Kv = (np.exp(-db / tm) - np.exp(-db / ts)) / kp
            grad[i, 0] -= alpha * ds * Kv
        for e in range(n_ev):
            d = tp - t_ev[e]
            if d > 0.0:
                d_m = np.exp(-d / tm)
                d_s = np.exp(-d / ts)
                Kv = (d_m - d_s) / kp
                grad[i, col_ev[e]] -= alpha * ds * Kv
    return grad


@njit(cache=True)
def backward_layer(W, t_post, i_post, lam, up, t_ev, col_ev, bias_t,
                   tm, ts, kp, u_floor):
    """Exact gradients of one layer (IFT over all spike pairs)."""
    n_post = t_post.shape[0]
    n_ev = t_ev.shape[0]
    grad = np.zeros_like(W)
    lam_prev = np.zeros(n_ev)
    for f in range(n_post):
        la = lam[f]
        if la == 0.0:
            continue
        upu = up[f]
        if u_floor > 0.0:
            upu = (1.0 if upu >= 0.0 else -1.0) * max(abs(upu), u_floor)
        alpha = la / upu
        nf = i_post[f]
        db = t_post[f] - bias_t
        if db > 0.0:
            Kv = (np.exp(-db / tm) - np.exp(-db / ts)) / kp
            grad[nf, 0] += -alpha * Kv
        for e in range(n_ev):
            d = t_post[f] - t_ev[e]
            if d > 0.0:
                d_m = np.exp(-d / tm)
                d_s = np.exp(-d / ts)
                Kv = (d_m - d_s) / kp
                Kdv = (-(1.0 / tm) * d_m + (1.0 / ts) * d_s) / kp
                c = col_ev[e]
                grad[nf, c] += -alpha * Kv
                lam_prev[e] += alpha * W[nf, c] * Kdv
    return grad, lam_prev


@njit(cache=True)
def voltage_readout_backward(W, t_ev, col_ev, bias_t, T, lam, tm, ts, kp):
    """Fixed-time voltage readout gradient."""
    n_cur = W.shape[0]
    n_ev = t_ev.shape[0]
    grad = np.zeros_like(W)
    lam_prev = np.zeros(n_ev)
    for i in range(n_cur):
        la = lam[i]
        if la == 0.0:
            continue
        db = T - bias_t
        if db > 0.0:
            Kv = (np.exp(-db / tm) - np.exp(-db / ts)) / kp
            grad[i, 0] += la * Kv
        for e in range(n_ev):
            d = T - t_ev[e]
            if d > 0.0:
                d_m = np.exp(-d / tm)
                d_s = np.exp(-d / ts)
                Kv = (d_m - d_s) / kp
                Kdv = (-(1.0 / tm) * d_m + (1.0 / ts) * d_s) / kp
                grad[i, col_ev[e]] += la * Kv
                lam_prev[e] -= la * W[i, col_ev[e]] * Kdv
    return grad, lam_prev


@njit(cache=True)
def charge_readout_backward(W, t_ev, col_ev, bias_t, T, lam, tm, ts, kp, g_inf):
    """Charge (integrated-voltage) readout gradient: u = sum W * G(T - t).

    G is the integral of the kernel K normalized by G(inf). For T large enough
    (T > t_max + ~4*tau_m) every spike contributes ~G(inf), so the readout is
    count-proportional, while the gradient through spike times is exact: the
    integrated voltage is a smooth function of spike times (unlike the raw
    count, which is piecewise-constant and non-differentiable).
    """
    n_cur = W.shape[0]
    n_ev = t_ev.shape[0]
    grad = np.zeros_like(W)
    lam_prev = np.zeros(n_ev)
    for i in range(n_cur):
        la = lam[i]
        if la == 0.0:
            continue
        db = T - bias_t
        if db > 0.0:
            d_m = np.exp(-db / tm)
            d_s = np.exp(-db / ts)
            Gv = ((tm - ts) - tm * d_m + ts * d_s) / kp / g_inf
            grad[i, 0] += la * Gv
        for e in range(n_ev):
            d = T - t_ev[e]
            if d > 0.0:
                d_m = np.exp(-d / tm)
                d_s = np.exp(-d / ts)
                Gv = ((tm - ts) - tm * d_m + ts * d_s) / kp / g_inf
                Kv = (d_m - d_s) / kp / g_inf
                grad[i, col_ev[e]] += la * Gv
                lam_prev[e] -= la * W[i, col_ev[e]] * Kv
    return grad, lam_prev


@njit(cache=True)
def forward_conv_layer(filters, t_in, bias_t, t_max, dt, tm, ts, kp, th,
                       max_spikes, alloc, H, W, C, K, S, gh, gw,
                       nf_pix, nf_k, pix_pos, pix_k, pix_n):
    """All firing times of one conv spiking layer (F filters over pixel grid).

    filters: (F, 1 + C*K*K) — column 0 = bias weight per filter, columns 1+ =
    the conv kernel. t_in: (C*H*W,) TTFS spike time per pixel (inf = silent).
    Uses the same exact root-find (grid-bracket + Newton) as forward_layer, but
    exploits the receptive-field structure so each pixel event only updates the
    F * (<=4) neurons whose patch contains it.
    """
    P = gh * gw
    F = filters.shape[0]
    n_out = F * P
    n_pix = C * H * W
    LK = nf_pix.shape[1]
    n_ev = 0
    ev_t = np.empty(n_pix)
    ev_p = np.empty(n_pix, dtype=np.int64)
    for p in range(n_pix):
        if np.isfinite(t_in[p]):
            ev_t[n_ev] = t_in[p]
            ev_p[n_ev] = p
            n_ev += 1
    for i in range(1, n_ev):          # insertion sort by time
        key_t = ev_t[i]
        key_p = ev_p[i]
        j = i - 1
        while j >= 0 and ev_t[j] > key_t:
            ev_t[j + 1] = ev_t[j]
            ev_p[j + 1] = ev_p[j]
            j -= 1
        ev_t[j + 1] = key_t
        ev_p[j + 1] = key_p

    C1 = np.zeros(n_out)
    C2 = np.zeros(n_out)
    L = th.copy()
    cnt = np.zeros(n_out, dtype=np.int64)
    spike_t = np.zeros(alloc)
    spike_i = np.zeros(alloc, dtype=np.int64)
    spike_up = np.zeros(alloc)
    n_sp = 0
    A_prev = np.zeros(n_out)
    peak_A = np.zeros(n_out)
    peak_t = np.zeros(n_out)
    grid_n = int(t_max / dt) + 1
    ev_ptr = 0
    e1b = np.exp(bias_t / tm)
    e2b = np.exp(bias_t / ts)
    for f in range(F):
        for pos in range(P):
            C1[f * P + pos] += filters[f, 0] * e1b
            C2[f * P + pos] += filters[f, 0] * e2b
    for k in range(1, grid_n):
        tk = k * dt
        C1b = C1.copy()
        C2b = C2.copy()
        while ev_ptr < n_ev and ev_t[ev_ptr] <= tk:
            p = ev_p[ev_ptr]
            e1e = np.exp(ev_t[ev_ptr] / tm)
            e2e = np.exp(ev_t[ev_ptr] / ts)
            for f in range(F):
                for m in range(pix_n[p]):
                    pos = pix_pos[p, m]
                    kk = pix_k[p, m]
                    ni = f * P + pos
                    wv = filters[f, 1 + kk]
                    C1[ni] += wv * e1e
                    C2[ni] += wv * e2e
            ev_ptr += 1
        em = np.exp(-tk / tm)
        es = np.exp(-tk / ts)
        A = np.zeros(n_out)
        for j in range(n_out):
            A[j] = (C1[j] * em - C2[j] * es) / kp
            if A[j] > peak_A[j]:
                peak_A[j] = A[j]
                peak_t[j] = tk
        tlo = np.full(n_out, tk - dt)
        Alo = A_prev.copy()
        while True:
            any_cross = False
            for j in range(n_out):
                if Alo[j] < L[j] and A[j] >= L[j]:
                    any_cross = True
                    break
            if not any_cross:
                break
            for j in range(n_out):
                if not (Alo[j] < L[j] and A[j] >= L[j]):
                    continue
                a_lo = tlo[j]
                b_hi = tk
                Lci = L[j]
                fk = j // P
                pos = j % P
                m = 0.5 * (a_lo + b_hi)
                for _ in range(15):
                    Av = 0.0
                    Apv = 0.0
                    if bias_t <= m:
                        d = m - bias_t
                        d_m = np.exp(-d / tm)
                        d_s = np.exp(-d / ts)
                        Av += filters[fk, 0] * (d_m - d_s) / kp
                        Apv += filters[fk, 0] * (-(1.0 / tm) * d_m
                                                 + (1.0 / ts) * d_s) / kp
                    for ll in range(LK):
                        pix = nf_pix[pos, ll]
                        if pix < 0:
                            continue
                        te = t_in[pix]
                        if te <= m:
                            d = m - te
                            d_m = np.exp(-d / tm)
                            d_s = np.exp(-d / ts)
                            wv = filters[fk, 1 + nf_k[pos, ll]]
                            Av += wv * (d_m - d_s) / kp
                            Apv += wv * (-(1.0 / tm) * d_m
                                         + (1.0 / ts) * d_s) / kp
                    step = (Av - Lci) / max(abs(Apv), 1e-12)
                    m = m - step
                    m = min(max(m, a_lo + 1e-12), b_hi - 1e-12)
                    if abs(Av - Lci) < 1e-13:
                        break
                tau = m
                Apv = 0.0
                if bias_t <= tau:
                    d = tau - bias_t
                    d_m = np.exp(-d / tm)
                    d_s = np.exp(-d / ts)
                    Apv += filters[fk, 0] * (-(1.0 / tm) * d_m
                                             + (1.0 / ts) * d_s) / kp
                for ll in range(LK):
                    pix = nf_pix[pos, ll]
                    if pix < 0:
                        continue
                    te = t_in[pix]
                    if te <= tau:
                        d = tau - te
                        d_m = np.exp(-d / tm)
                        d_s = np.exp(-d / ts)
                        Apv += filters[fk, 1 + nf_k[pos, ll]] * (
                            -(1.0 / tm) * d_m + (1.0 / ts) * d_s) / kp
                if n_sp >= alloc:
                    new_alloc = alloc * 2
                    nt = np.zeros(new_alloc)
                    ni = np.zeros(new_alloc, dtype=np.int64)
                    nu = np.zeros(new_alloc)
                    for m in range(n_sp):
                        nt[m] = spike_t[m]
                        ni[m] = spike_i[m]
                        nu[m] = spike_up[m]
                    spike_t = nt
                    spike_i = ni
                    spike_up = nu
                    alloc = new_alloc
                spike_t[n_sp] = tau
                spike_i[n_sp] = j
                spike_up[n_sp] = Apv
                n_sp += 1
                cnt[j] += 1
                oldL = L[j]
                L[j] = oldL + th[j]
                if max_spikes >= 0 and cnt[j] >= max_spikes:
                    L[j] = np.inf
                tlo[j] = tau
                Alo[j] = oldL
        A_prev = A
    return spike_t[:n_sp], spike_i[:n_sp], spike_up[:n_sp], peak_A, peak_t, cnt


@njit(cache=True)
def backward_conv_layer(filters, t_post, i_post, lam, up, t_in, bias_t,
                        tm, ts, kp, u_floor, rev_alpha, rev_T, gh, gw,
                        nf_pix, nf_k, peak_A, peak_t, cnt, theta):
    """Exact event gradient + revival channel for one conv spiking layer."""
    P = gh * gw
    F = filters.shape[0]
    n_post = t_post.shape[0]
    LK = nf_pix.shape[1]
    n_pix = t_in.shape[0]
    g = np.zeros_like(filters)
    lam_prev = np.zeros(n_pix)
    for f in range(n_post):
        la = lam[f]
        if la == 0.0:
            continue
        upu = up[f]
        if u_floor > 0.0:
            upu = (1.0 if upu >= 0.0 else -1.0) * max(abs(upu), u_floor)
        alpha = la / upu
        nidx = i_post[f]
        fk = nidx // P
        pos = nidx % P
        db = t_post[f] - bias_t
        if db > 0.0:
            Kv = (np.exp(-db / tm) - np.exp(-db / ts)) / kp
            g[fk, 0] += -alpha * Kv
        for ll in range(LK):
            pix = nf_pix[pos, ll]
            if pix < 0:
                continue
            d = t_post[f] - t_in[pix]
            if d > 0.0:
                d_m = np.exp(-d / tm)
                d_s = np.exp(-d / ts)
                Kv = (d_m - d_s) / kp
                Kdv = (-(1.0 / tm) * d_m + (1.0 / ts) * d_s) / kp
                kk = nf_k[pos, ll]
                g[fk, 1 + kk] += -alpha * Kv
                lam_prev[pix] += alpha * filters[fk, 1 + kk] * Kdv
    if rev_alpha > 0.0:
        for j in range(F * P):
            if cnt[j] > 0:
                continue
            fk = j // P
            pos = j % P
            u = peak_A[j] - theta[j]
            if u >= 0.0:
                continue
            s = 1.0 / (1.0 + np.exp(-u / rev_T))
            ds = s * (1.0 - s) / rev_T
            if ds <= 0.0:
                continue
            tp = peak_t[j]
            db = tp - bias_t
            if db > 0.0:
                Kv = (np.exp(-db / tm) - np.exp(-db / ts)) / kp
                g[fk, 0] -= rev_alpha * ds * Kv
            for ll in range(LK):
                pix = nf_pix[pos, ll]
                if pix < 0:
                    continue
                te = t_in[pix]
                if np.isfinite(te) and te <= tp:
                    d = tp - te
                    d_m = np.exp(-d / tm)
                    d_s = np.exp(-d / ts)
                    Kv = (d_m - d_s) / kp
                    kk = nf_k[pos, ll]
                    g[fk, 1 + kk] -= rev_alpha * ds * Kv
    return g, lam_prev


def encode(x, thr=0.92, t_max=30.0, power=2.0):
    """Encode continuous pixel intensity into a single TTFS spike time."""
    x = np.clip(x, 0.0, 1.0)
    out = np.full_like(x, np.inf, dtype=np.float64)
    active = x > 0.01
    out[active] = t_max * (1.0 - x[active] ** power)
    return out


class MSNN:
    def __init__(self, sizes, tau_m=15.0, tau_s=4.0, theta=1.0, t_max=40.0,
                 w_scale=0.2, seed=0, bias=True, bias_init=1.5,
                 revival_alpha=0.0, revival_T=0.3):
        self.sizes = list(sizes)
        self.bias = bias
        self.n_layers = len(sizes) - 1
        self.tau_m = float(tau_m)
        self.tau_s = float(tau_s)
        self.revival_alpha = float(revival_alpha)
        self.revival_T = float(revival_T)
        self.conv_meta = None
        if np.isscalar(theta):
            self.theta = [np.full(b, float(theta)) for b in sizes[1:]]
        else:
            self.theta = [np.array(th, dtype=np.float64) for th in theta]
        self.t_max = float(t_max)
        if np.isscalar(bias_init):
            bias_init = [float(bias_init)] * self.n_layers
        rng = np.random.default_rng(seed)
        self.W = []
        for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            in_dim = a + (1 if bias else 0)
            w = (rng.standard_normal((b, in_dim)) * w_scale).astype(np.float64)
            if bias:
                w[:, 0] = rng.uniform(0.5 * bias_init[k], 1.5 * bias_init[k], b)
            self.W.append(w)

    @property
    def _kpeak(self):
        if self.tau_m == self.tau_s:
            return math.e ** -1
        s = (self.tau_m * self.tau_s / (self.tau_m - self.tau_s)) \
            * math.log(self.tau_m / self.tau_s)
        return math.exp(-s / self.tau_m) - math.exp(-s / self.tau_s)

    def _K(self, s):
        s = np.asarray(s, dtype=np.float64)
        out = np.zeros_like(s)
        pos = s > 0.0
        out[pos] = (np.exp(-s[pos] / self.tau_m)
                    - np.exp(-s[pos] / self.tau_s)) / self._kpeak
        return out

    def _G(self, s):
        """Normalized integral of the kernel: G(inf) = 1, G(0) = 0."""
        s = np.asarray(s, dtype=np.float64)
        out = np.zeros_like(s)
        pos = s > 0.0
        g_inf = (self.tau_m - self.tau_s) / self._kpeak
        out[pos] = ((self.tau_m - self.tau_s)
                    - self.tau_m * np.exp(-s[pos] / self.tau_m)
                    + self.tau_s * np.exp(-s[pos] / self.tau_s)) / self._kpeak / g_inf
        return out

    @staticmethod
    def _flatten(spikes):
        lens = np.array([len(s) for s in spikes])
        j = np.repeat(np.arange(len(spikes)), lens)
        t = np.concatenate(spikes) if lens.sum() else np.zeros(0)
        return t, j

    def _spikes_from_single(self, t_in):
        return [np.array([t]) if np.isfinite(t) else np.zeros(0)
                for t in t_in]

    def first_spikes(self, spikes_layer):
        return np.array([s[0] if len(s) else np.inf for s in spikes_layer])

    def last_spikes(self, spikes_layer):
        return np.array([s[-1] if len(s) else np.inf for s in spikes_layer])

    def readout_voltage(self, spikes, T, bias_t=None):
        if bias_t is None:
            bias_t = [0.0] * self.n_layers
        W = self.W[-1]
        tp, jp = self._flatten(spikes[-2])
        Kv = self._K(T - tp)
        u = W[:, jp + 1] @ Kv
        u += W[:, 0] * self._K(T - bias_t[-1])
        for i, s in enumerate(spikes[-1]):
            u[i] -= self.theta[-1][i] * sum(1 for t in s if t < T)
        return u

    def readout_rate(self, spikes, bias_t=None):
        """Rate (spike-count) readout: u_i = sum_j W_out[i,j] * cnt_j + bias.

        Counts are class-discriminative here while spike *times* are not, so this
        avoids the time-weighting K(T-t) that attenuates the rate signal.
        """
        if bias_t is None:
            bias_t = [0.0] * self.n_layers
        W = self.W[-1]
        cnt = np.array([len(s) for s in spikes[-2]], dtype=np.float64)
        u = W[:, 1:] @ cnt
        u += W[:, 0] * self._K(self.t_max - bias_t[-1])
        return u

    def readout_charge(self, spikes, T=None, bias_t=None):
        """Charge (integrated voltage) readout with exact gradients.

        u_i = sum_j W_out[i,j] * G(T - t_j), where G is the normalized integral
        of the kernel. With T = t_max + ~4*tau_m every spike contributes ~G(inf),
        so the readout is count-proportional but remains smooth in spike times
        (exact gradient, unlike the raw count readout).
        """
        if bias_t is None:
            bias_t = [0.0] * self.n_layers
        if T is None:
            T = self.t_max + 4.0 * self.tau_m
        W = self.W[-1]
        tp, jp = self._flatten(spikes[-2])
        u = W[:, jp + 1] @ self._G(T - tp)
        u += W[:, 0] * self._G(T - bias_t[-1])
        return u

    def loss_and_grad_ce_voltage(self, u, target, nu=5.0):
        u = np.asarray(u, dtype=np.float64)
        logits = u / nu
        logits -= logits.max()
        z = np.exp(logits).sum()
        p = np.exp(logits) / z
        loss = -math.log(max(p[target], 1e-300))
        dL_du = (p - np.eye(len(u))[target]) / nu
        return loss, dL_du, False

    def loss_and_grad_ce(self, t_first, target, nu=5.0):
        t_first = np.asarray(t_first, dtype=np.float64)
        if not np.isfinite(t_first[target]):
            return np.nan, np.zeros_like(t_first), True
        min_t = np.min(t_first)
        logits = (min_t - t_first) / nu
        logits = np.maximum(logits, -700.0)
        z = np.exp(logits).sum()
        p = np.exp(logits) / z
        loss = -math.log(max(p[target], 1e-300))
        dL_dt = -(p - np.eye(len(t_first))[target]) / nu
        return loss, dL_dt, False


class FastMSNN(MSNN):
    """Numba-accelerated FastMSNN engine."""

    def forward(self, t_in, max_hidden_spikes=None, bias_t=None):
        if bias_t is None:
            bias_t = [0.0] * self.n_layers
        spikes = [self._spikes_from_single(t_in)]
        self._up = [None] * (self.n_layers + 1)
        self._flat = [None] * (self.n_layers + 1)
        self._peak = [None] * (self.n_layers + 1)
        t_in_f, j_in_f = self._flatten(spikes[0])
        self._flat[0] = (t_in_f, j_in_f, np.zeros(0))
        if max_hidden_spikes is None:
            cap_list = [-1] * self.n_layers
        elif np.isscalar(max_hidden_spikes):
            cap_list = [max_hidden_spikes] * self.n_layers
        else:
            cap_list = list(max_hidden_spikes) + [-1]
        for l in range(self.n_layers):
            cap = cap_list[l] if l < self.n_layers - 1 else -1
            if l == 0 and self.conv_meta is not None:
                cm = self.conv_meta
                n_cur = self.W[0].shape[0] * cm["P"]
                alloc = n_cur * ((cap + 1) if cap > 0 else 64)
                st, si, sup, peak_A, peak_t, cnt = forward_conv_layer(
                    self.W[0], t_in, bias_t[0], self.t_max, 0.1,
                    self.tau_m, self.tau_s, self._kpeak, self.theta[0], cap,
                    alloc, cm["H"], cm["W"], cm["C"], cm["K"], cm["S"],
                    cm["gh"], cm["gw"], cm["nf_pix"], cm["nf_k"],
                    cm["pix_pos"], cm["pix_k"], cm["pix_n"])
                self._t_in = t_in
            else:
                t_ev, j_ev = self._flatten(spikes[l])
                order = np.argsort(t_ev, kind="stable")
                t_ev, j_ev = t_ev[order], j_ev[order]
                col_ev = j_ev + 1
                n_cur = self.W[l].shape[0]
                alloc = n_cur * ((cap + 1) if cap > 0 else 64)
                st, si, sup, peak_A, peak_t, cnt = forward_layer(self.W[l], t_ev, col_ev, bias_t[l],
                                            self.t_max, 0.1, self.tau_m, self.tau_s,
                                            self._kpeak, self.theta[l], cap, alloc)
            if l == 0 and self.conv_meta is not None:
                n_cur = self.W[0].shape[0] * cm["P"]
            spikes_cur = [[] for _ in range(n_cur)]
            up_cur = [[] for _ in range(n_cur)]
            for m in range(st.shape[0]):
                spikes_cur[si[m]].append(st[m])
                up_cur[si[m]].append(sup[m])
            spikes.append(spikes_cur)
            self._up[l + 1] = up_cur
            self._flat[l + 1] = (st, si, sup)
            self._peak[l + 1] = (peak_A, peak_t, cnt)
        return spikes

    def backward(self, spikes, dL_dt_out, u_floor=0.0, l_from=0, bias_t=None,
                 readout="first", readout_T=None):
        if bias_t is None:
            bias_t = [0.0] * self.n_layers
        dL_dW = [None] * self.n_layers
        for l in range(self.n_layers - 1, l_from - 1, -1):
            if l == self.n_layers - 1 and readout == "rate":
                t_post, i_post, up = self._flat[l]
                lam = np.asarray(dL_dt_out, dtype=np.float64)
                cnt_h = np.array([len(s) for s in spikes[-2]], dtype=np.float64)
                grad = np.zeros_like(self.W[l])
                grad[:, 1:] = np.outer(lam, cnt_h)
                grad[:, 0] = lam * self._K(
                    (readout_T if readout_T is not None else self.t_max)
                    - bias_t[l])
                lam_neuron = self.W[l][:, 1:].T @ lam
                lam_prev = lam_neuron[i_post]
                dL_dW[l] = grad
                continue
            if l == self.n_layers - 1 and readout == "charge":
                t_ev, j_ev, _ = self._flat[l]
                read_T = readout_T if readout_T is not None \
                    else self.t_max + 4.0 * self.tau_m
                grad, lam_prev = charge_readout_backward(
                    self.W[l], t_ev, j_ev + 1, bias_t[l], read_T,
                    np.asarray(dL_dt_out, dtype=np.float64),
                    self.tau_m, self.tau_s, self._kpeak,
                    (self.tau_m - self.tau_s) / self._kpeak)
                dL_dW[l] = grad
                continue
            if l == self.n_layers - 1 and readout == "voltage":
                t_ev, j_ev, _ = self._flat[l]
                grad, lam_prev = voltage_readout_backward(
                    self.W[l], t_ev, j_ev + 1, bias_t[l], readout_T,
                    np.asarray(dL_dt_out, dtype=np.float64),
                    self.tau_m, self.tau_s, self._kpeak)
                dL_dW[l] = grad
                continue
            if l == self.n_layers - 1:
                if readout == "last":
                    t_post = np.array([s[-1] if len(s) else np.inf
                                       for s in spikes[l + 1]])
                    up = np.array([u[-1] if len(u) else np.inf
                                   for u in self._up[l + 1]])
                else:
                    t_post = np.array([s[0] if len(s) else np.inf
                                       for s in spikes[l + 1]])
                    up = np.array([u[0] if len(u) else np.inf
                                   for u in self._up[l + 1]])
                i_post = np.arange(len(spikes[l + 1]))
                lam = np.asarray(dL_dt_out, dtype=np.float64)
            else:
                t_post, i_post, up = self._flat[l + 1]
                lam = lam_prev
            if l == 0 and self.conv_meta is not None:
                cm = self.conv_meta
                peak_A, peak_t, cnt = self._peak[1]
                g, lam_prev = backward_conv_layer(
                    self.W[0], t_post, i_post, lam, up, self._t_in, bias_t[0],
                    self.tau_m, self.tau_s, self._kpeak, u_floor,
                    self.revival_alpha, self.revival_T, cm["gh"], cm["gw"],
                    cm["nf_pix"], cm["nf_k"], peak_A, peak_t, cnt,
                    self.theta[0])
                dL_dW[0] = g
                continue
            t_ev, j_ev, _ = self._flat[l]
            col_ev = j_ev + 1
            grad, lam_prev = backward_layer(
                self.W[l], t_post, i_post, lam, up, t_ev, col_ev,
                bias_t[l], self.tau_m, self.tau_s, self._kpeak, u_floor)
            if l < self.n_layers - 1 and self.revival_alpha > 0.0:
                peak_A, peak_t, cnt = self._peak[l + 1]
                rgrad = revival_layer(
                    self.W[l], t_ev, col_ev, bias_t[l], peak_A, peak_t,
                    self.theta[l], cnt, self.revival_alpha, self.revival_T,
                    self.tau_m, self.tau_s, self._kpeak)
                grad = grad + rgrad
            dL_dW[l] = grad
        return dL_dW
