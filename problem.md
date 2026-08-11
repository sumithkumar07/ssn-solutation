# The Mathematical Problem: Non-Differentiable Spikes & The SNN Death Attractor

To train Spiking Neural Networks (SNNs) mathematically without approximations, we must solve two distinct but coupled mathematical obstructions:

---

## 1. The Classical Obstruction: Non-Differentiable Spike Cliffs

A spiking neuron is a hybrid dynamical system. Its sub-threshold membrane potential $u_i(t)$ evolves continuously but resets abruptly when it crosses a threshold $\theta$:
$$u_i(t) = A_i(t) - \theta \cdot n_i(t^-)$$
where $n_i(t)$ is the number of spikes fired by neuron $i$ before time $t$, and $A_i(t)$ is the continuous input drive:
$$A_i(t) = b_i K(t) + \sum_j w_{ij} \sum_g K(t - t_j^g)$$
with kernel $K(s) = (e^{-s/\tau_m} - e^{-s/\tau_s})/k_{\text{peak}}$.

### The Calculus Breakdown
The output spike train $S_i(t) = \sum_f \delta(t - t_i^f)$ depends on the weights $W$ through the discrete firing times $t_i^f(W)$, which are defined implicitly by the crossing condition:
$$A_i(t_i^f(W); W) = \theta \cdot f$$
The map from potential $u$ to spike $S$ is a discontinuous Heaviside step function. Its classical derivative is a Dirac delta:
$$\frac{d\Theta}{du} = \delta(u - \theta)$$
This derivative is zero almost everywhere (yielding zero gradient for all non-crossing times) and infinite at the crossing point. Standard backpropagation-through-time (BPTT) fails.

### The Adjoint & Saltation Solution (From Research 4)
Using the Implicit Function Theorem (IFT) and hybrid systems theory, the exact gradient of the loss $L(W)$ with respect to weight $w_{ij}$ exists almost everywhere and can be computed via event-based backpropagation:
$$\frac{\partial L}{\partial w_{ij}} = \sum_f \frac{\partial L}{\partial t_i^f} \frac{\partial t_i^f}{\partial w_{ij}}$$
$$\frac{\partial t_i^f}{\partial w_{ij}} = - \frac{\sum_g K(t_i^f - t_j^g)}{A'_i(t_i^f)}$$
The inter-neuron gradient flows via:
$$\frac{\partial t_i^f}{\partial t_j^g} = - w_{ij} \frac{K'(t_i^f - t_j^g)}{A'_i(t_i^f)}$$
Using subtractive reset, the event graph is acyclic, meaning we can backpropagate gradients exactly through the network without needing complex saltation matrices.

---

## 2. The Real-World Obstruction: The Hidden Death Attractor

Even with mathematically exact gradients (verified via finite differences to $\le 10^{-10}$ relative error), SNNs fail to match Artificial Neural Network (ANN) accuracy on complex, high-dimensional tasks (e.g., CIFAR-10).

### The Mathematical Mechanism of Representation Collapse
When training on complex datasets, the optimizer attempts to minimize the loss by delaying or suppressing incorrect spikes. Under the exact gradient equations, this is achieved by driving hidden weights $w_{ij}$ negative.

As weights shrink:
1. **The Firing Event Disappears:** The membrane potential $u_i(t)$ fails to reach the threshold $\theta$.
2. **The Gradient Zeroes Out:** When a neuron becomes silent (no longer fires), it has no firing time $t_i^f$. In the exact event-based gradient equations:
   $$\text{If } n_i(T) = 0, \quad \frac{\partial L}{\partial w_{ij}} = 0$$
3. **The Dead State is Stable:** Because the gradient for a silent neuron is exactly zero, the optimizer can never update its weights to make it fire again. The neuron is trapped in a permanent dead state.

### The Consequence
Under exact gradients, the hidden layer undergoes a **representation collapse** (activity decays from $\sim 3.0$ spikes/neuron at initialization to $<0.15$ spikes/neuron during training). This leaves the network with insufficient capacity, creating a persistent $+0.23$ accuracy gap on CIFAR-10 compared to an ANN baseline.

---

## 🎯 Our Focus in Research 6
We are **not** trying to invent a new surrogate gradient. We have the exact gradients. 
Our goal is to **solve the SNN hidden death attractor** and **close the accuracy gap on CIFAR-10** using mathematically clean techniques that preserve the exact gradient framework.
