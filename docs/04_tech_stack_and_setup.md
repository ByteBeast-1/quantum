# Document 4: Tech Stack & Optimal Hardware Execution
## Quantum Bayesian Neural Networks (QBNN)

> [!TIP]
> **Hardware & Software Synthesis**
> This document outlines the highly specialized probabilistic programming stack required for this architecture. It provides low-level optimization instructions tailored to execute efficiently on your specific **ASUS laptop equipped with an NVIDIA RTX 3050 GPU**.

---

## 1. The Deep Tech Stack Overview

To simulate quantum mechanics, compute probability distributions, and execute forward-mode derivatives simultaneously, we require a stack that exceeds the capabilities of standard frameworks like PyTorch or TensorFlow.

### Core Frameworks
* **JAX (jax, jaxlib)**: 
  - **The Engine:** Developed by Google, JAX acts like NumPy but compiles code to run blazingly fast on GPUs using XLA (Accelerated Linear Algebra).
  - **Why it is non-negotiable:** JAX provides vectorization (mapping quantum inner products across massive datasets without slow Python loops) and custom gradients (allowing us to analytically define the derivative of the non-differentiable quantum measurement).
* **NumPyro (numpyro)**:
  - **The Optimizer:** A probabilistic programming library built specifically on JAX.
  - **Why it is non-negotiable:** It provides highly optimized implementations of the NUTS (No-U-Turn Sampler), which leverages JAX's trajectories to explore the probability distribution with extreme efficiency on GPUs.
* **Python 3.8+**: Core execution language.
* **Matplotlib**: For generating high-fidelity visualizations of the likelihood convergence and prediction confidence intervals.

---

## 2. Hardware Optimization: The ASUS RTX 3050 Advantage

You are executing this on an **ASUS laptop featuring an NVIDIA RTX 3050 GPU**. 
The RTX 3050 utilizes the Ampere architecture, equipped with thousands of CUDA cores and typically 4GB of dedicated VRAM. 

### Why the GPU is Critical
Simulating Quantum Phase Estimation classically requires sampling from complex probability distributions for *every single inner product* in the network, across thousands of MCMC steps. On a CPU, this creates a massive bottleneck. JAX compiles these operations directly into kernels that execute concurrently across the RTX 3050's CUDA cores, delivering a massive speedup over CPU execution.

### VRAM Management (Critical for 4GB RTX 3050)
Because the RTX 3050 laptop GPU is limited to 4GB of VRAM, JAX's default behavior (which selfishly attempts to pre-allocate 90% of all GPU memory) will likely cause Out-Of-Memory (OOM) crashes during heavy MCMC sampling. 

**Optimization Flag:** You must restrict JAX's memory allocation to prevent Windows OS crashes.

---

## 3. Step-by-Step Optimal Setup Instructions

Execute the following commands in your terminal (Command Prompt / PowerShell) to build the optimal environment.

### Step 3.1: Create an Isolated Environment
```powershell
python -m venv qbnn_env
.\qbnn_env\Scripts\activate
```

### Step 3.2: Install JAX with RTX 3050 CUDA Support
Ensure your NVIDIA drivers are up to date on your ASUS laptop. Then install the CUDA version of JAX (which supports Ampere GPUs).
```powershell
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

### Step 3.3: Install Probabilistic Libraries
```powershell
pip install numpyro matplotlib numpy
```

### Step 3.4: Configure the Code for GPU & Memory Limits
1. **Memory Target:** Open your PowerShell terminal and set the JAX memory fraction limit before running the script:
   ```powershell
   $env:XLA_PYTHON_CLIENT_MEM_FRACTION="0.75"
   ```
   *(This leaves 25% of your VRAM for Windows Display, giving JAX the remaining 3GB to operate safely).*

2. **Code Modification:** In the file `scripts/uci/data_generator.py`, locate the platform configuration line (around line 76):
   ```python
   numpyro.set_platform('cpu')
   ```
   **You MUST change this to:**
   ```python
   numpyro.set_platform('gpu')
   ```

### Step 3.5: Execute the Master Pipeline
Navigate to the UCI scripts directory and initiate a run. Below is the optimal command to test the pipeline on the Boston Housing dataset, using a highly constrained quantum simulation (n=6 qubits) with low-rank factorization:

```powershell
cd C:\Users\sande\OneDrive\Desktop\QUANTUM\scripts\uci
python data_generator.py -ci True -cp False -lri True -n 6 --dataset boston -s 0 --num_hidden 50 --seed 42
```

**What you will see:** 
The NumPyro progress bar will appear. Because your RTX 3050 is handling the XLA compilation and vectorization, the Warmup (1000 steps) and Sampling (2000 steps) phases will execute smoothly and rapidly, capturing the quantum uncertainty directly into your posterior parameters.
