# %% [markdown]
# # Quantum Bayesian Neural Network - Step-by-Step Demo
# This interactive script allows you to run the project cell-by-cell in VS Code.
# It proves to your faculty exactly how the math works under the hood!

# %%
# STEP 1: The Tech Stack (Why NO QISKIT?)
# We use JAX instead of IBM's Qiskit. Why? 
# Qiskit is great for building discrete circuits, but it cannot calculate Custom Forward-Gradients (JVP) 
# seamlessly inside a massive Bayesian loop. JAX simulates the quantum physics directly as matrices 
# and compiles them to XLA (super-fast GPU code), allowing us to calculate physics and gradients simultaneously!

import sys
import jax.numpy as jnp
import jax.random as random
import numpy as np

# Add directories to path so we can import our custom modules
sys.path.append(r'c:\Users\sande\OneDrive\Desktop\QUANTUM\scripts')

from quantum_simulation.quantum_computer import Quantum_Computer
from uci.data_generator import get_data

print("Libraries loaded. JAX Quantum Engine ready.")

# %%
# STEP 2: Load and Normalize the Data
# We grab the Boston dataset and Z-score normalize it so it safely fits into quantum wave amplitudes.

X_train, Y_train, X_test, D_X, D_Y, Y_mean, Y_std = get_data(dataset='boston', split=0)

print(f"Data Loaded! We have {X_train.shape[0]} training houses.")
print(f"First house features (Normalized): {X_train[0][:3]}...")

# %%
# STEP 3: Setup the Quantum Computer Simulator
# We initialize a 6-qubit quantum simulator built entirely from scratch in JAX.

n_qubits = 6
qc = Quantum_Computer(n=n_qubits)

print(f"Quantum Simulator Initialized with {n_qubits} Precision Qubits.")
print(f"Total parallel quantum states evaluated per step: {2**n_qubits} simultaneous states.")

# %%
# STEP 4: The Quantum Forward Pass (Simulating Phase Estimation)
# Let's take two random arrays (acting as Data and Weights) and force the quantum 
# computer to calculate their dot product using the Quantum Phase Estimation (QPE) circuit.

rng_key = random.PRNGKey(42)
vector_1 = jnp.array([0.5, -0.5, 0.5, 0.5])
vector_2 = jnp.array([0.5, 0.5, -0.5, 0.5])

# This function applies the Hadamard gates, the Controlled-U gates, and the IQFT!
noisy_dot_product = qc.quantum_inner_product_estimation(rng_key, vector_1, vector_2)

print(f"True Mathematical Dot Product: {jnp.dot(vector_1, vector_2)}")
print(f"Quantum QPE Output:            {noisy_dot_product}")
print("\nNotice the Quantum Shot Noise! The quantum answer is slightly off due to wave collapse.")

# %%
# STEP 5: Why We Survive the Noise (The NUTS Sampler)
# If we used standard Backpropagation, the noise you see above would crash the AI.
# Instead, we pass this noisy quantum output into the NUTS sampler. 
# NUTS expects the noise and uses it as "exploration jitter" to find a Probability Distribution of weights.
print("To see the massive NUTS Bayesian optimization run, execute `python scripts/uci/data_generator.py` in your terminal.")
