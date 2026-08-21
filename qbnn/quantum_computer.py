"""L3: Quantum substrate.

Simulates Quantum Phase Estimation (QPE), amplitude estimation, and Inner
Product Estimation (IPE), plus the custom_jvp gradient bridge that lets NUTS
differentiate through a non-differentiable measurement.

Ported from scripts/quantum_simulation/quantum_computer.py. The physics is
unchanged; two numerical-robustness fixes are marked FIX below.

ARCHITECTURAL INVARIANT: exactly ONE circuit execution per estimate.
There is no median-evaluation loop anywhere in this file, and none may be
added -- eliminating it is the entire novelty of the method.
"""
from __future__ import annotations

from functools import partial

import jax.lax as lax
import jax.numpy as jnp
import jax.random as random
from jax import custom_jvp, vmap

# Threshold below which a squared sine is treated as an exact zero.
_TINY = 1e-12


@partial(custom_jvp, nondiff_argnums=(0,))
def quantum_inner_product_estimation_func(qc, rng_key, vector_1, vector_2):
    """Simulate IPE for two vectors.

    The free-function form is required because custom_jvp does not compose with
    bound methods (google/jax#2483).

    FIX (B12): the legacy code declared nondiff_argnums=(0, 1), marking the
    PRNG key as a STATIC argument. Static arguments must be hashable, and a key
    array is not. On jax 0.6-era releases this slipped through; on jax 0.10 it
    aborts with "non-canonical constant of type ndarray" the moment NUTS takes
    a forward-mode derivative -- i.e. the full-quantum-inference path could not
    run at all on a modern stack. The key is now a normal traced argument; only
    the (hashable) Quantum_Computer stays static.

    Returns the estimated inner product of the two ORIGINAL (un-normalized)
    vectors, carrying one shot of physical phase-estimation noise.
    """
    assert vector_1.shape[0] == vector_2.shape[0]

    norm_1 = jnp.linalg.norm(vector_1)
    norm_2 = jnp.linalg.norm(vector_2)

    # FIX (B11a): a zero-norm vector produced NaN via 0/0. Guard the divisor;
    # the result is still multiplied by the true (zero) norm below, so a zero
    # vector correctly yields an inner product of exactly 0.
    safe_1 = jnp.where(norm_1 > _TINY, norm_1, 1.0)
    safe_2 = jnp.where(norm_2 > _TINY, norm_2, 1.0)

    normalized_1 = vector_1 / safe_1
    normalized_2 = vector_2 / safe_2

    # Exact inner product of unit vectors, mapped into the amplitude range [0,1].
    normalized_exact_inner = jnp.dot(normalized_1, normalized_2)
    normalized_exact_inner = jnp.clip(normalized_exact_inner, -1.0, 1.0)
    transformed_exact = (normalized_exact_inner + 1.0) / 2.0

    estimated_amplitude = qc.amplitude_estimation(rng_key, transformed_exact)

    # Back to [-1, 1], then rescale by the original norms.
    estimated_inner_product = estimated_amplitude * 2.0 - 1.0
    return estimated_inner_product * norm_1 * norm_2


@quantum_inner_product_estimation_func.defjvp
def quantum_inner_product_estimation_func_jvp(qc, primals, tangents):
    """Forward-mode derivative of IPE, evaluated ON the quantum device.

    d<u,v> = <v, du> + <u, dv>. Each term is itself estimated with one
    independent single-shot IPE call, so the JVP costs 2 extra circuit
    executions per estimate and remains unbiased.

    The tangent of the PRNG key is discarded: randomness is not a differentiable
    quantity (JAX types its tangent as float0).
    """
    rng_key, vector_1, vector_2 = primals
    _, vector_1_dot, vector_2_dot = tangents

    rng_key_forward, rng_key_rest = random.split(rng_key)
    rng_key_diff_1, rng_key_diff_2 = random.split(rng_key_rest)

    primal_out = qc.quantum_inner_product_estimation(
        rng_key_forward, vector_1, vector_2)

    tangent_out = (
        qc.quantum_inner_product_estimation(rng_key_diff_1, vector_2, vector_1_dot)
        + qc.quantum_inner_product_estimation(rng_key_diff_2, vector_1, vector_2_dot)
    )
    return primal_out, tangent_out


class Quantum_Computer:
    """An n-qubit phase-estimation register."""

    def __init__(self, n: int):
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self.n = n

    # Value-based hash/eq so that instances with the same precision share JIT
    # cache entries instead of forcing a retrace per object.
    def __hash__(self):
        return hash((type(self).__name__, self.n))

    def __eq__(self, other):
        return isinstance(other, Quantum_Computer) and other.n == self.n

    # -------------------------------------------------------------- physics
    def _phase_estimation(self, rng_key, omega):
        """Sample an estimate of phase omega from the QPE output distribution.

        Distribution from Nielsen & Chuang, 10th Anniversary Ed., pp. 221-224.
        This single random draw IS the shot noise -- the whole point.
        """
        two_n = 2 ** self.n
        spacing = 1.0 / two_n

        integer_values = jnp.arange(0, two_n, 1)
        phase_values = integer_values * spacing

        closest_index = jnp.argmin(lax.abs(phase_values - omega))
        closest_integer = integer_values[closest_index]      # 'b' in N&C
        delta = omega - phase_values[closest_index]

        numer = (jnp.sin(jnp.pi * (two_n * delta - integer_values))) ** 2
        denom = (jnp.sin(jnp.pi * (delta - integer_values / two_n))) ** 2

        # FIX (B11b): when omega lands exactly on a grid point, delta == 0 and
        # the l == 0 term is 0/0 -> NaN. This is reachable with ordinary
        # inputs: antiparallel vectors give amplitude 0 -> omega = 0, and
        # parallel vectors give amplitude 1 -> omega = 0.5, both exact grid
        # points. Measured on the legacy code, the resulting array is
        # [NaN, ~1e-16, ...] summing to ~1e-11 -- i.e. numerically garbage.
        # It still returned the right phase, but only because jax's
        # random.choice lands on index 0 when the CDF is NaN. The correctness
        # was accidental, not designed. The analytic limit of the 0/0 term is
        # 1, which is what we substitute, plus an explicit renormalization.
        probabilities = jnp.where(
            denom > _TINY,
            numer / ((two_n ** 2) * denom),
            jnp.where(numer > _TINY, 0.0, 1.0),
        )

        # The N&C formula is for |b + l mod 2^n>; shift so index l is the
        # probability of measuring phase value l.
        probabilities = jnp.roll(probabilities, closest_integer)
        probabilities = probabilities / jnp.sum(probabilities)

        return random.choice(key=rng_key, a=phase_values, p=probabilities)

    def amplitude_estimation(self, rng_key, amplitude):
        """Estimate an amplitude in [0,1] by phase-estimating omega = asin(sqrt(A))/pi."""
        amplitude = jnp.clip(amplitude, 0.0, 1.0)
        omega = jnp.arcsin(jnp.sqrt(amplitude)) / jnp.pi
        estimated_phase = self._phase_estimation(rng_key, omega)
        return (jnp.sin(jnp.pi * estimated_phase)) ** 2

    # -------------------------------------------------------------- linear algebra
    def quantum_inner_product_estimation(self, rng_key, vector_1, vector_2):
        """One single-shot IPE call. See module docstring for the invariant."""
        return quantum_inner_product_estimation_func(self, rng_key, vector_1, vector_2)

    def matrix_vector_product(self, rng_key, matrix, vector):
        """Matrix-vector product where every row dot product is one IPE call."""
        assert matrix.ndim == 2
        assert vector.ndim == 1
        assert matrix.shape[1] == vector.shape[0]

        keys = random.split(rng_key, matrix.shape[0])
        return vmap(
            lambda k, row: self.quantum_inner_product_estimation(k, row, vector),
            in_axes=(0, 0), out_axes=0,
        )(keys, matrix)

    def matrix_matrix_product(self, rng_key, matrix_1, matrix_2):
        """Matrix-matrix product: N x D_out independent single-shot IPE calls."""
        assert matrix_1.ndim == 2
        assert matrix_2.ndim == 2
        assert matrix_1.shape[1] == matrix_2.shape[0]

        keys = random.split(rng_key, matrix_2.shape[1])
        return vmap(
            lambda k, col: self.matrix_vector_product(k, matrix_1, col),
            in_axes=(0, 1), out_axes=1,
        )(keys, matrix_2)
