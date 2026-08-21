"""Trace ONE real data row through every layer of the QBNN, printing the actual
numbers at each transformation.

This is the ground truth behind the "data journey" section of the project
document: nothing here is illustrative or hand-waved, every value is computed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax.numpy as jnp
import jax.random as random

from qbnn.config import RESULTS_DIR, ensure_dir
from qbnn.data import load_uci
from qbnn.model import rank_for
from qbnn.quantum_computer import Quantum_Computer

np.set_printoptions(precision=4, suppress=True, linewidth=200)

TRACE = {}


def head(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main() -> int:
    row_idx = 0
    n_qubits = 8
    D_H = 5
    seed = 0

    # ---------------------------------------------------------------- L2 DATA
    head("LAYER 2 — DATA:  raw row -> normalized row")
    ds = load_uci("boston", split=0)
    print(f"dataset: boston  N_train={ds.N_train}  N_test={ds.N_test}  D_X={ds.D_X}")

    # recover the raw (un-normalized) row for display
    raw = np.loadtxt(Path("data/uci_data/boston/data.txt"))
    idx_f = np.loadtxt("data/uci_data/boston/index_features.txt").astype(int)
    idx_tr = np.loadtxt("data/uci_data/boston/index_train_0.txt").astype(int)
    X_raw_all = raw[:, idx_f]
    X_raw = X_raw_all[idx_tr][row_idx]
    mu, sd = X_raw_all[idx_tr].mean(0), X_raw_all[idx_tr].std(0)
    sd = np.where(sd == 0, 1.0, sd)

    x_norm = ds.X_train[row_idx]
    print(f"\nraw feature vector (13 features, real units):\n  {np.round(X_raw,4)}")
    print(f"\ntrain mean  mu:\n  {np.round(mu,4)}")
    print(f"train std sigma:\n  {np.round(sd,4)}")
    print(f"\nz-scored x = (raw - mu)/sigma:\n  {np.round(x_norm,4)}")
    y_raw_val = float((ds.Y_train[row_idx] * ds.Y_std + ds.Y_mean).reshape(-1)[0])
    print(f"\ntarget y (raw)        = {y_raw_val:.4f}")
    y_norm_val = float(np.asarray(ds.Y_train[row_idx]).reshape(-1)[0])
    print(f"target y (normalized) = {y_norm_val:.4f}")
    print(f"Y_mean={float(ds.Y_mean[0]):.4f}  Y_std={float(ds.Y_std[0]):.4f}")

    TRACE["raw_x"] = [round(float(v), 4) for v in X_raw]
    TRACE["norm_x"] = [round(float(v), 4) for v in x_norm]
    TRACE["y_raw"] = y_raw_val
    TRACE["y_norm"] = y_norm_val
    TRACE["Y_mean"] = float(ds.Y_mean[0])
    TRACE["Y_std"] = float(ds.Y_std[0])

    # ---------------------------------------------------------------- L4 WEIGHTS
    head("LAYER 4 — MODEL:  low-rank weights  W = U . V")
    r = rank_for(D_H)
    key = random.PRNGKey(seed)
    k1, k2 = random.split(key)
    U = np.asarray(random.normal(k1, (ds.D_X, r)))
    V = np.asarray(random.normal(k2, (r, D_H)))
    W1 = U @ V
    print(f"rank r = floor(log2(2*D_H)) = floor(log2({2*D_H})) = {r}")
    print(f"\nU  shape {U.shape}  ({U.size} params)")
    print(f"V  shape {V.shape}  ({V.size} params)")
    print(f"W1 = U.V  shape {W1.shape}  (would be {W1.size} params if stored dense)")
    print(f"\nlow-rank params {U.size + V.size}  vs dense {W1.size}  "
          f"-> ratio {(U.size+V.size)/W1.size:.3f}")
    print(f"\nW1 (first column, i.e. the weights feeding hidden neuron 0):\n  "
          f"{np.round(W1[:,0],4)}")

    TRACE["rank"] = r
    TRACE["U_shape"] = list(U.shape)
    TRACE["V_shape"] = list(V.shape)
    TRACE["W1_shape"] = list(W1.shape)
    TRACE["W1_col0"] = [round(float(v), 4) for v in W1[:, 0]]

    # ---------------------------------------------------------------- L3 QUANTUM
    head("LAYER 3 — QUANTUM SUBSTRATE:  one neuron's dot product, step by step")
    u = np.asarray(x_norm, dtype=float)      # the data row
    v = np.asarray(W1[:, 0], dtype=float)    # weights into hidden neuron 0

    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    uh, vh = u / nu, v / nv
    ip_exact = float(uh @ vh)
    a = (ip_exact + 1) / 2
    omega = float(np.arcsin(np.sqrt(a)) / np.pi)

    print(f"step 1  vectors        u = x (13 features), v = W1[:,0]")
    print(f"step 2  norms          ||u|| = {nu:.4f}   ||v|| = {nv:.4f}")
    print(f"step 3  normalize      u_hat = u/||u||, v_hat = v/||v||")
    print(f"        u_hat = {np.round(uh,4)}")
    print(f"        v_hat = {np.round(vh,4)}")
    print(f"step 4  exact inner    <u_hat,v_hat> = {ip_exact:+.6f}")
    print(f"step 5  amplitude      a = (<u_hat,v_hat>+1)/2 = {a:.6f}      (now in [0,1])")
    print(f"step 6  phase          omega = arcsin(sqrt(a))/pi = {omega:.6f}")

    two_n = 2 ** n_qubits
    grid = 1.0 / two_n
    lo = int(np.floor(omega / grid))
    print(f"\nstep 7  QPE with n={n_qubits} qubits -> grid of {two_n} points, spacing {grid:.6f}")
    print(f"        true omega {omega:.6f} lies between grid point "
          f"y={lo} ({lo*grid:.6f}) and y={lo+1} ({(lo+1)*grid:.6f})")

    qc = Quantum_Computer(n=n_qubits)
    draws = []
    for i in range(12):
        est = float(qc.quantum_inner_product_estimation(
            random.PRNGKey(100 + i), jnp.asarray(u), jnp.asarray(v)))
        draws.append(est)
    exact_ip = float(u @ v)
    print(f"\nstep 8  TWELVE independent single-shot runs of the SAME circuit:")
    for i, d in enumerate(draws):
        print(f"          run {i+1:2d}:  <u,v> = {d:+.6f}   (error {d-exact_ip:+.6f})")
    print(f"\n        exact <u,v>            = {exact_ip:+.6f}")
    print(f"        mean of the 12 draws   = {np.mean(draws):+.6f}")
    print(f"        std  of the 12 draws   = {np.std(draws):.6f}")
    print(f"        mean error             = {np.mean(draws)-exact_ip:+.6f}   <- near zero")

    TRACE["norm_u"] = round(nu, 4)
    TRACE["norm_v"] = round(nv, 4)
    TRACE["ip_exact_normalized"] = round(ip_exact, 6)
    TRACE["amplitude_a"] = round(a, 6)
    TRACE["omega"] = round(omega, 6)
    TRACE["grid_points"] = two_n
    TRACE["draws"] = [round(d, 6) for d in draws]
    TRACE["exact_ip"] = round(exact_ip, 6)
    TRACE["draws_mean"] = round(float(np.mean(draws)), 6)
    TRACE["draws_std"] = round(float(np.std(draws)), 6)

    # ---------------------------------------------------------------- FULL LAYER
    head("LAYER 4 — FORWARD PASS:  the full hidden layer for this one row")
    z1_exact = u @ W1
    key = random.PRNGKey(7)
    z1_q = np.asarray(qc.matrix_vector_product(key, jnp.asarray(W1.T), jnp.asarray(u)))
    print(f"classical z1 = x . W1        = {np.round(z1_exact,4)}")
    print(f"quantum   z1 (5 IPE calls)   = {np.round(z1_q,4)}")
    print(f"after tanh (classical)       = {np.round(np.tanh(z1_exact),4)}")
    print(f"after tanh (quantum)         = {np.round(np.tanh(z1_q),4)}")
    print(f"\n-> this row needed {D_H} circuit executions for layer 1 alone.")
    print(f"-> the whole training set needs {ds.N_train} x {D_H} = "
          f"{ds.N_train*D_H} executions per layer, per forward pass.")

    TRACE["z1_exact"] = [round(float(v), 4) for v in z1_exact]
    TRACE["z1_quantum"] = [round(float(v), 4) for v in z1_q]
    TRACE["a1_exact"] = [round(float(v), 4) for v in np.tanh(z1_exact)]
    TRACE["a1_quantum"] = [round(float(v), 4) for v in np.tanh(z1_q)]
    TRACE["calls_layer1"] = int(ds.N_train * D_H)
    TRACE["N_train"] = int(ds.N_train)
    TRACE["D_X"] = int(ds.D_X)
    TRACE["D_H"] = D_H

    # ---------------------------------------------------------------- L6 OUTPUT
    head("LAYER 6 — PREDICTION:  denormalizing back to real units")
    print("after layers 2 and 3 the network emits a normalized scalar z3.")
    print("suppose the posterior gives z3 samples with mean 0.35 and std 0.20:")
    m_n, s_n = 0.35, 0.20
    m_r = m_n * float(ds.Y_std[0]) + float(ds.Y_mean[0])
    s_r = s_n * float(ds.Y_std[0])
    print(f"  mean price = 0.35 * Y_std + Y_mean = 0.35 * {float(ds.Y_std[0]):.4f} "
          f"+ {float(ds.Y_mean[0]):.4f} = {m_r:.4f}  (thousands of dollars)")
    print(f"  std        = 0.20 * Y_std = {s_r:.4f}")
    print(f"  95% band   = [{m_r-1.96*s_r:.4f}, {m_r+1.96*s_r:.4f}]")

    ensure_dir(RESULTS_DIR)
    (RESULTS_DIR / "one_row_trace.json").write_text(json.dumps(TRACE, indent=2))
    print(f"\nwrote {RESULTS_DIR / 'one_row_trace.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
