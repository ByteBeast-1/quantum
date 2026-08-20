# Document 2: Approach & Methodology
## Quantum Bayesian Neural Networks (QBNN)

> [!TIP]
> **Core Methodology**
> This document details the exact algorithmic approach used to solve the quantum neural network bottlenecks. All mathematical formulas have been converted to readable plain text format.

---

## 1. The Base Paper: Foundation and Findings

**Reference:** *"Quantum Bayesian Neural Networks"* by Noah Berner et al. (2021).

### The Approach They Pioneered
The authors addressed the fragility of quantum circuits by placing quantum math inside a classical Bayesian framework. Instead of using standard quantum circuits trained with slow, fragile "parameter-shift rules", they:

1. Replaced the classical matrix multiplications in a Bayesian Neural Network with **Quantum Inner Product Estimation (IPE)**.
2. Utilized **Markov Chain Monte Carlo (MCMC)** -- specifically the NUTS algorithm -- to explore the weight space.
3. Designed a **Custom Forward-Mode Gradient** to enable differentiation through the noisy quantum simulator, allowing MCMC to operate without standard backpropagation.

### The Results
The authors demonstrated that despite the aggressive noise injected by the Quantum Simulator (using between 4 to 10 precision qubits), the QBNN converged successfully on standard UCI benchmark datasets (Boston Housing, Energy, etc.). The Bayesian probability system effectively acts as a filter, absorbing the quantum measurement noise into the model's overall uncertainty.

---

## 2. Our Approach: Bridging Quantum and Bayesian Domains

To execute this architecture efficiently, we apply a specific methodology tailored for the quantum-classical boundary.

### Step A: Shrinking Weights via Low-Rank Factorization
To map large neural network parameter spaces onto limited quantum qubits, we abandon full-size weight matrices. 

For a neural layer, the weight matrix (W) is factorized into two much smaller matrices (U and V):
W = U * V

Where the "Rank" (the inner dimension bridging U and V) is constrained to:
Rank = floor( log2(2 * Hidden_Nodes) )

This extreme logarithmic compression ensures the parameters can be encoded into quantum states using a feasible number of qubits.

### Step B: The Quantum Circuit Execution (IPE)
The forward pass is delegated to the quantum domain. To compute the dot product of an input vector (X) and a weight column (W):

1. **Amplitude Encoding:** Vectors are normalized (divided by their length) and loaded into quantum states.
2. **Quantum Circuit Evolution:** A Quantum Phase Estimation circuit applies operations to a target qubit register, where the result correlates to the inner product.
3. **Measurement:** A Quantum Fourier Transform extracts the phase. The measurement collapses the qubits into a discrete state, representing a NOISY estimate of the phase.
4. **Classical Reconstruction:** The phase is mapped back to the inner product: 
   Estimated Dot Product = (2 * sin^2(Phase * Pi) - 1) * Length(X) * Length(W)

### Step C: Fixing the Broken Gradients (Custom JVP)
Because the quantum measurement is a probabilistic collapse, reverse-mode automatic differentiation is mathematically impossible. 

**Our Approach:** We implement a custom JAX derivative rule (a Jacobian-Vector Product or JVP). The derivative of a dot product is mathematically exact:
Derivative(X * W) = (Derivative(X) * W) + (X * Derivative(W))

We evaluate these partial derivatives *using the quantum inner product estimator itself*, creating a fully quantum gradient pipeline that bypasses the non-differentiable collapse.

### Step D: Bayesian Inference (MCMC / NUTS)
With the custom gradient rule supplying valid (albeit noisy) directions, the **NUTS MCMC Sampler** explores the landscape of possible U and V matrices. NUTS calculates trajectories to accept or reject weight configurations. Because MCMC evaluates the *likelihood* over many steps, the random quantum shot noise averages out, preventing the catastrophic divergence seen in standard networks.

---

## 3. The Quantum Ideology

The core ideology driving this approach is **Noise Resilience via Probabilistic Computation**. 

Classical models demand absolute precision. The current quantum industry spends billions on "Quantum Error Correction" to artificially force noisy qubits to behave perfectly. 

Our approach flips this paradigm: **We embrace the noise.** By defining the learning problem as a Bayesian probability space rather than a deterministic optimization space, the quantum hardware's inherent randomness becomes a natural component of the network's uncertainty. This is a profound shift in how quantum algorithms can be designed for near-term utility today, without waiting decades for perfect error correction.
