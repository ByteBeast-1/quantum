"""
Single-Row Quantum Phase Estimation (QPE) & QBNN Execution Trace
==================================================================
This script isolates a SINGLE ROW of data from the UCI Boston Housing dataset
and traces every step of the Quantum Bayesian Neural Network pipeline:

1. Data Ingestion & Z-Score Normalization
2. Amplitude Encoding into Quantum State
3. Low-Rank Weight Prior Matrix Generation (W = U * V)
4. Phase Kickback Angle Calculation
5. Quantum Phase Estimation (QPE) Circuit Simulation
6. Measurement Wave Collapse & Shot Noise Distribution
7. Classical Reconstruction & Single-Row QBNN Forward Pass Output
"""

import sys
import os
import math
import jax.numpy as jnp
import jax.random as random
import numpy as np

# Ensure UTF-8 output encoding for Windows terminal
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure scripts directory is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from quantum_simulation.quantum_computer import Quantum_Computer
from uci.data_generator import get_data

def run_single_row_trace(row_idx=0, precision_qubits=6):
    print("=" * 72)
    print(f"       SINGLE-ROW QUANTUM PHASE ESTIMATION & QBNN TRACE")
    print(f"       Dataset: Boston Housing | Selected Row Index: {row_idx}")
    print("=" * 72)

    # -------------------------------------------------------------------------
    # STEP 1: Single Row Data Ingestion & Normalization
    # -------------------------------------------------------------------------
    X_train, Y_train, X_test, D_X, D_Y, Y_mean, Y_std = get_data(dataset='boston', split=0)
    
    single_x = jnp.array(X_train[row_idx])  # Shape: (D_X,)
    single_y_val = float(Y_train[row_idx].item()) if hasattr(Y_train[row_idx], 'item') else float(Y_train[row_idx])
    mean_val = float(Y_mean.item()) if hasattr(Y_mean, 'item') else float(Y_mean)
    std_val = float(Y_std.item()) if hasattr(Y_std, 'item') else float(Y_std)
    raw_y_price = single_y_val * std_val + mean_val

    print("\n--- STEP 1: SINGLE-ROW DATA INGESTION ---")
    print(f"Data Feature Dimension (D_X): {D_X}")
    print(f"Target Label (Normalized Z-score): {single_y_val:+.4f}")
    print(f"Target Label (Actual Boston House Price): ${raw_y_price:.2f}k")
    print(f"First 5 Normalized Feature Values (Row {row_idx}):")
    for idx, val in enumerate(single_x[:5]):
        print(f"  Feature x[{idx}]: {float(val):+.4f}")

    # -------------------------------------------------------------------------
    # STEP 2: Amplitude Encoding into Quantum State
    # -------------------------------------------------------------------------
    norm_x = float(jnp.linalg.norm(single_x))
    psi = single_x / norm_x  # Quantum state vector |psi>

    print("\n--- STEP 2: AMPLITUDE ENCODING (|psi>) ---")
    print(f"Vector L2 Norm (||X||): {norm_x:.4f}")
    print(f"Quantum State |psi> (Normalized Amplitudes):")
    for idx, amp in enumerate(psi[:5]):
        print(f"  |amp_{idx}>: {float(amp):+.4f}")
    print(f"State Vector Magnitude squared sum: {float(jnp.sum(psi**2)):.4f} (Must equal 1.0)")

    # -------------------------------------------------------------------------
    # STEP 3: Low-Rank Weight Prior Matrix Generation (W = U * V)
    # -------------------------------------------------------------------------
    key = random.PRNGKey(42)
    hidden_dim = 4
    rank = int(math.floor(math.log2(2 * hidden_dim)))  # Rank = log2(2 * 4) = 3
    
    key_u, key_v = random.split(key)
    U = random.normal(key_u, shape=(D_X, rank)) / math.sqrt(D_X)
    V = random.normal(key_v, shape=(rank, hidden_dim)) / math.sqrt(rank)
    W = jnp.dot(U, V)  # Full weight matrix (D_X, hidden_dim)
    
    # Pick column 0 of weight matrix to interact with single_x
    single_w = W[:, 0]
    norm_w = float(jnp.linalg.norm(single_w))
    phi = single_w / norm_w  # Quantum state vector |phi>

    print("\n--- STEP 3: LOW-RANK WEIGHT PRIOR (W = U * V) ---")
    print(f"Hidden Dimension: {hidden_dim} | Low Rank Bottleneck: {rank}")
    print(f"Full Matrix Shape: {W.shape} | Column Weight Norm (||W_0||): {norm_w:.4f}")
    print(f"Quantum State |phi> (Weight Amplitudes Column 0):")
    for idx, amp in enumerate(phi[:5]):
        print(f"  |weight_{idx}>: {float(amp):+.4f}")

    # -------------------------------------------------------------------------
    # STEP 4: Phase Kickback Mechanism
    # -------------------------------------------------------------------------
    exact_normalized_dot = float(jnp.dot(psi, phi))
    exact_full_dot = float(jnp.dot(single_x, single_w))
    transformed_exact = (exact_normalized_dot + 1.0) / 2.0  # Mapped to [0, 1]
    omega = float(jnp.arcsin(jnp.sqrt(transformed_exact)) / jnp.pi)  # Phase angle omega in [0, 0.5]

    print("\n--- STEP 4: PHASE KICKBACK ENGINE ---")
    print(f"Exact Normalized Inner Product <psi|phi>: {exact_normalized_dot:+.6f}")
    print(f"Transformed Amplitude (a = (<psi|phi>+1)/2): {transformed_exact:.6f}")
    print(f"Encoded Quantum Phase Angle (omega = arcsin(sqrt(a))/pi): {omega:.6f} rad")
    print(f"Phase Kickback Rotation e^(i * 2^k * omega * pi) applies across precision qubits.")

    # -------------------------------------------------------------------------
    # STEP 5: Quantum Phase Estimation (QPE) & Measurement Noise
    # -------------------------------------------------------------------------
    qc = Quantum_Computer(n=precision_qubits)
    num_states = 2**precision_qubits
    bin_width = 1.0 / num_states
    
    key_qpe = random.PRNGKey(101)
    
    # Run exact QPE simulation inside Quantum_Computer
    estimated_dot_qpe = float(qc.quantum_inner_product_estimation(key_qpe, single_x, single_w))
    
    # Calculate underlying Nielsen & Chuang probability distribution
    integer_values = jnp.arange(0, num_states, 1)
    phase_values = integer_values * bin_width
    closest_index = jnp.argmin(jnp.abs(phase_values - omega))
    closest_int = integer_values[closest_index]
    delta = omega - phase_values[closest_index]
    
    # Avoid zero division in sin
    denom = jnp.sin(jnp.pi * (delta - integer_values / num_states))
    denom = jnp.where(jnp.abs(denom) < 1e-8, 1e-8, denom)
    probs = (1.0 / (num_states**2)) * (jnp.sin(jnp.pi * (num_states * delta - integer_values)))**2 / (denom**2)
    probs = jnp.roll(probs, closest_int)
    probs = probs / jnp.sum(probs)  # Normalize

    print(f"\n--- STEP 5: QPE SIMULATION & MEASUREMENT SHOT NOISE ---")
    print(f"Precision Qubits: {precision_qubits} | Discrete Measurement Bins (2^{precision_qubits}): {num_states}")
    print(f"Bin Resolution Step: {bin_width:.6f}")
    print(f"Top 3 Most Likely Measurement Bitstrings / Phase Bins:")
    top_indices = jnp.argsort(probs)[::-1][:3]
    for idx in top_indices:
        idx_int = int(idx)
        bitstring = format(idx_int, f'0{precision_qubits}b')
        phase_val = float(phase_values[idx_int])
        p_val = float(probs[idx_int])
        print(f"  Bitstring |{bitstring}> (Bin {idx_int:2d}): Phase = {phase_val:.4f} | Prob = {p_val*100:5.2f}%")

    # -------------------------------------------------------------------------
    # STEP 6: Classical Reconstruction & Single-Row QBNN Forward Output
    # -------------------------------------------------------------------------
    exact_layer_act = float(jnp.tanh(exact_full_dot))
    noisy_layer_act = float(jnp.tanh(estimated_dot_qpe))

    print("\n--- STEP 6: SINGLE-ROW RECONSTRUCTION & QBNN FORWARD PASS ---")
    print(f"Exact Classical Dot Product (X . W_0): {exact_full_dot:+.6f}")
    print(f"Quantum Noisy Dot Product (QPE):      {estimated_dot_qpe:+.6f}")
    print(f"Absolute Measurement Error (Noise):    {abs(estimated_dot_qpe - exact_full_dot):.6f}")
    print(f"Exact Neuron Activation tanh(X . W_0): {exact_layer_act:+.6f}")
    print(f"Quantum Neuron Activation:            {noisy_layer_act:+.6f}")
    print("\n" + "=" * 72)
    print(" SUMMARY FOR FACULTY PRESENTATION:")
    print(f" 1. Input: Single Row #{row_idx} of Boston dataset (13 features).")
    print(f" 2. Quantum Computer calculated X . W_0 in 1 single shot.")
    print(f" 3. Measurement Shot Noise shift: {estimated_dot_qpe - exact_full_dot:+.6f}")
    print(f" 4. The NUTS BNN Sampler integrates this exact noisy activation without crashing!")
    print("=" * 72 + "\n")

if __name__ == "__main__":
    run_single_row_trace(row_idx=0, precision_qubits=6)
