"""Gate-level quantum circuit for Inner Product Estimation (IPE).

The rest of this project SIMULATES phase estimation statistically: it samples
directly from the Nielsen & Chuang output distribution without ever building
gates. That is fast and correct, but it is an abstraction. This module builds
the actual circuit, so the abstraction can be cross-validated against real
quantum operations.

THE CIRCUIT
-----------
Goal: estimate <u,v> for unit vectors u, v in ONE circuit execution.

  1. Amplitude encoding      m = ceil(log2 D) qubits hold |u> or |v>
  2. Hadamard test           maps the inner product onto an ancilla amplitude:
                               a = |<good|A|0>|^2 = (1 + <u,v>) / 2
  3. Amplitude estimation    QPE on the Grover operator Q = A S_0 A^dag S_chi
                             extracts `a` with n precision qubits
  4. Inverse QFT + measure   the measured integer y gives omega = y / 2^n,
                             and  a_hat = sin^2(pi * omega)
  5. Decode                  <u,v> = 2*a_hat - 1, rescaled by ||u|| ||v||

WHY AMPLITUDE ESTIMATION RATHER THAN JUST MEASURING THE ANCILLA
---------------------------------------------------------------
A plain Hadamard test also yields a = (1+<u,v>)/2, but only as a *frequency* --
recovering it to precision eps needs O(1/eps^2) repetitions. That repetition is
exactly the median-evaluation loop this project exists to eliminate. Amplitude
estimation folds the repetition into coherent circuit depth instead, so ONE
execution suffices. The circuit built here is the physical justification for
the "one shot per estimate" invariant.

Register layout (qubit indices):
    [0 .. n-1]      precision / counting register  (measured)
    [n]             Hadamard-test ancilla          (the "good" flag)
    [n+1 .. n+m]    data register                  (amplitude-encoded vectors)
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import StatePreparation


# ----------------------------------------------------------------- encoding
def pad_to_power_of_two(vec: np.ndarray) -> np.ndarray:
    """Normalize and zero-pad a vector so its length is a power of two."""
    v = np.asarray(vec, dtype=float).reshape(-1)
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("cannot amplitude-encode the zero vector")
    v = v / norm
    dim = 1 << max(1, int(math.ceil(math.log2(len(v)))))
    out = np.zeros(dim)
    out[:len(v)] = v
    return out / np.linalg.norm(out)


def n_data_qubits(dim: int) -> int:
    """Qubits needed to amplitude-encode a `dim`-dimensional vector.

    This is the answer to the faculty question about qubit scaling: the count
    depends on the FEATURE DIMENSION, not the number of dataset rows.
    """
    return max(1, int(math.ceil(math.log2(dim))))


# ----------------------------------------------------------------- operator A
def build_A(u: np.ndarray, v: np.ndarray) -> Tuple[QuantumCircuit, int]:
    """The state-preparation operator A for the Hadamard test.

    A|0> puts amplitude sqrt(a) on the 'good' subspace (ancilla = |1>), where
        a = (1 + <u_hat, v_hat>) / 2.

    Derivation of the branch structure:
        |0>_a|0>_d
        --H-->            (|0> + |1>)/sqrt(2) |0>_d
        --ctrl prep-->    (|0>|u> + |1>|v>) / sqrt(2)
        --H-->            1/2 [ |0>(|u>+|v>) + |1>(|u>-|v>) ]
        P(ancilla=0) = (1 + <u|v>)/2
    A final X moves that probability onto |1>, so 'good' == ancilla is set.
    """
    su, sv = pad_to_power_of_two(u), pad_to_power_of_two(v)
    if su.shape != sv.shape:
        raise ValueError(f"dimension mismatch: {su.shape} vs {sv.shape}")

    m = int(math.log2(su.size))
    qc = QuantumCircuit(1 + m, name="A")

    data = list(range(1, 1 + m))
    qc.h(0)
    qc.append(StatePreparation(su).control(1, ctrl_state=0), [0] + data)
    qc.append(StatePreparation(sv).control(1, ctrl_state=1), [0] + data)
    qc.h(0)
    qc.x(0)                      # good subspace := ancilla |1>
    return qc, m


def build_Q(A: QuantumCircuit, m: int) -> QuantumCircuit:
    """Grover / amplitude-amplification operator  Q = A S_0 A^dag S_chi.

    S_chi  : phase flip on the good subspace (ancilla |1>)   -> Z on ancilla
    S_0    : reflection about |0...0>                        -> X's + MCZ + X's
    """
    nq = 1 + m
    qc = QuantumCircuit(nq, name="Q")
    allq = list(range(nq))

    # S_chi : mark the good subspace
    qc.z(0)

    # A^dag
    qc.append(A.inverse().to_gate(label="A†"), allq)

    # S_0 : reflect about the all-zero state
    qc.x(allq)
    if nq == 1:
        qc.z(0)
    else:
        qc.h(nq - 1)
        qc.mcx(list(range(nq - 1)), nq - 1)
        qc.h(nq - 1)
    qc.x(allq)

    # A
    qc.append(A.to_gate(label="A"), allq)

    # global phase: the canonical Grover operator carries an overall minus sign
    qc.global_phase += math.pi
    return qc


def inverse_qft(n: int) -> QuantumCircuit:
    """Explicit inverse QFT on n qubits (written out rather than imported, so
    the figure shows the actual gate structure)."""
    qc = QuantumCircuit(n, name="IQFT")
    for i in range(n // 2):
        qc.swap(i, n - i - 1)
    for j in range(n):
        for k in range(j):
            qc.cp(-math.pi / float(2 ** (j - k)), k, j)
        qc.h(j)
    return qc


# ----------------------------------------------------------------- full circuit
def build_ipe_circuit(u: np.ndarray, v: np.ndarray, n_precision: int = 4,
                      measure: bool = True) -> QuantumCircuit:
    """The complete single-shot IPE circuit.

    Returns a circuit on n_precision + 1 + m qubits whose measured integer y
    decodes to an estimate of <u_hat, v_hat>.
    """
    if n_precision < 1:
        raise ValueError("n_precision must be >= 1")

    A, m = build_A(u, v)
    Q = build_Q(A, m).to_gate(label="Q")

    qr_p = QuantumRegister(n_precision, "prec")
    qr_a = QuantumRegister(1, "anc")
    qr_d = QuantumRegister(m, "data")
    qc = QuantumCircuit(qr_p, qr_a, qr_d)

    # 1. superposition over the counting register
    qc.h(qr_p)

    # 2. prepare the good/bad superposition
    qc.append(A.to_gate(label="A"), [qr_a[0]] + list(qr_d))
    qc.barrier()

    # 3. controlled powers of Q -- this is where coherent repetition replaces
    #    the classical median loop
    cQ = Q.control(1)
    for j in range(n_precision):
        for _ in range(2 ** j):
            qc.append(cQ, [qr_p[j], qr_a[0]] + list(qr_d))
    qc.barrier()

    # 4. inverse QFT decodes the accumulated phase
    qc.append(inverse_qft(n_precision).to_gate(label="IQFT"), qr_p)

    if measure:
        cr = ClassicalRegister(n_precision, "y")
        qc.add_register(cr)
        qc.measure(qr_p, cr)
    return qc


# ----------------------------------------------------------------- decoding
def decode_amplitude(y: int, n_precision: int) -> float:
    """Measured counting-register integer -> estimated amplitude a_hat."""
    omega = y / (2 ** n_precision)
    return float(math.sin(math.pi * omega) ** 2)


def decode_inner_product(y: int, n_precision: int,
                         norm_u: float, norm_v: float) -> float:
    """Full decode: measured integer -> estimate of the ORIGINAL inner product."""
    a_hat = decode_amplitude(y, n_precision)
    return (2.0 * a_hat - 1.0) * norm_u * norm_v


def exact_amplitude(u: np.ndarray, v: np.ndarray) -> float:
    """The amplitude the circuit is designed to estimate: a = (1 + <u,v>)/2."""
    su, sv = pad_to_power_of_two(u), pad_to_power_of_two(v)
    return float((np.dot(su, sv) + 1.0) / 2.0)


# ----------------------------------------------------------------- execution
def run_ipe_circuit(u: np.ndarray, v: np.ndarray, n_precision: int = 4,
                    shots: int = 1, seed: Optional[int] = None) -> Dict:
    """Execute the circuit on the Aer simulator and decode the result.

    shots=1 is the project's operating point -- one circuit execution per
    estimate. Larger `shots` is for characterizing the output DISTRIBUTION,
    not for averaging away noise in production.
    """
    from qiskit_aer import AerSimulator
    from qiskit import transpile

    qc = build_ipe_circuit(u, v, n_precision, measure=True)
    backend = AerSimulator(seed_simulator=seed)
    tqc = transpile(qc, backend, optimization_level=1)
    counts = backend.run(tqc, shots=shots).result().get_counts()

    norm_u = float(np.linalg.norm(np.asarray(u, dtype=float)))
    norm_v = float(np.linalg.norm(np.asarray(v, dtype=float)))

    dist = {}
    estimates = []
    for bits, c in counts.items():
        y = int(bits.replace(" ", ""), 2)
        dist[y] = dist.get(y, 0) + c
        estimates.extend([decode_inner_product(y, n_precision, norm_u, norm_v)] * c)

    return {
        "counts": dist,
        "estimates": np.array(estimates),
        "exact": float(np.dot(np.asarray(u, float), np.asarray(v, float))),
        "exact_amplitude": exact_amplitude(u, v),
        "n_precision": n_precision,
        "depth": qc.depth(),
        "num_qubits": qc.num_qubits,
        "n_data_qubits": n_data_qubits(len(np.asarray(u).reshape(-1))),
    }
