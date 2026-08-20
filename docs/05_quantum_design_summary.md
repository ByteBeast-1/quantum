# Document 5: Quantum Design and Architecture Summary
## Quantum Bayesian Neural Networks (QBNN)

---

## 1. The Quantum Circuit Design

This circuit replaces the standard matrix multiplication in a neural network. It calculates the dot product between your Data (X) and your Weights (W) using a classic quantum algorithm called Quantum Phase Estimation (QPE).

Here is the visual quantum circuit diagram (drawn in standard text), followed by how it works:

```text
=============================================================================
                  THE QUANTUM INNER PRODUCT CIRCUIT
=============================================================================
                   [ Step 1 ]       [ Step 2 ]            [ Step 3 ]
                 Superposition     Controlled U           Inverse QFT & Measure
Precision Qubit 1: |0> ---[ H ]----------o--------------------|        |---[ Measure ] --> Bit 1
                                         |                    |  IQFT  |
Precision Qubit 2: |0> ---[ H ]----------|-------o------------|        |---[ Measure ] --> Bit 2
                                         |       |            |        |
    ... (Up to n)                        |       |            |        |
Precision Qubit n: |0> ---[ H ]----------|-------|-------o----|        |---[ Measure ] --> Bit n
                                         |       |       |
                                       [ U^1 ] [ U^2 ] [ U^2^n ]
                                         |       |       |
State Qubits (Data):  |psi> -------------|-------|-------|--------------------------
                                         |       |       |
State Qubits (Weight):|phi> -------------|-------|-------|--------------------------
=============================================================================
```

### Step-by-Step Breakdown of the Quantum Design:

**1. The Inputs (State Preparation)**
We start with two sets of qubits:
* **Precision Qubits:** A row of `n` qubits (usually 4, 6, 8, or 10) that all start at `|0>`. These act as the "ruler" that will measure the answer.
* **State Qubits:** The actual data (X) and weights (W). We use Amplitude Encoding to shrink these vectors and pack them into the quantum states `|psi>` and `|phi>`.

**2. Superposition (The `H` Gates)**
We apply a Hadamard Gate `[ H ]` to all the precision qubits. This puts them into a state of quantum superposition (being 0 and 1 at the same time). This allows the quantum computer to evaluate all possible answers simultaneously.

**3. Controlled Unitary Evolution (The `o --- [ U ]` Gates)**
This is where the actual math happens. We apply "Controlled-Unitary" operations. Think of `U` as a special quantum operation that reflects the angle between your data and your weights. The precision qubits control how many times `U` is applied to the data.
* Qubit 1 applies `U` 1 time.
* Qubit 2 applies `U` 2 times.
* Qubit `n` applies `U` 2^n times. This "kicks back" a quantum phase (an invisible rotation) into the precision qubits based on the exact dot product of the data and weights.

**4. Inverse Quantum Fourier Transform (IQFT)**
Right now, the answer is hidden inside invisible phases. We run the precision qubits through an Inverse Quantum Fourier Transform. This is a powerful quantum operation that forces all those invisible phases to interfere with each other—canceling out wrong answers and amplifying the right answer—turning the phase into a readable binary number.

**5. Measurement (The Source of our Noise!)**
Finally, we measure the precision qubits. Because of quantum physics, the IQFT doesn't perfectly align with the exact mathematical answer. It creates a Probability Distribution (from Nielsen & Chuang). When we measure the qubits, the wave collapses and gives us a binary string (like `101101`).
We take that binary string, convert it back into a decimal number, and that is our **Noisy Estimated Dot Product!** We then pass that number straight into the Bayesian Neural Network.

---

## 2. The Master Architecture

Here is the complete, end-to-end architecture of our project. The architecture is built on a 5-step pipeline that bridges classical data processing, simulated quantum mechanics, and Bayesian probability.

### The Visual Blueprint

```text
=============================================================================
                       THE QBNN MASTER ARCHITECTURE
=============================================================================
[ PART 1: DATA INGESTION & STANDARDIZATION ]
       |
       v
  ( Raw Data X, Labels Y ) ----[ Z-Score Normalization ]----> ( Scaled X, Scaled Y )
       |
       v
=============================================================================
[ PART 2: BAYESIAN PRIOR INITIALIZATION (Low-Rank Factorization) ]
       
   Instead of a massive full-rank weight matrix W, the system 
   generates two small probability-based matrices U and V:
   
      U ~ Normal_Distribution(Mean=0, Variance=1)
      V ~ Normal_Distribution(Mean=0, Variance=1)
      
   Effective Weight Matrix:  W = U * V
=============================================================================
       |
       v
[ PART 3: THE QUANTUM FORWARD PASS (Matrix Multiplication via IPE) ]
   For each Neural Network Layer: Output = tanh( Input * W )
   
   How the Quantum Simulator computes "Input * W" :
   
   +-------------------------------------------------------------+
   |  (a) Normalize vectors to length 1                          |
   |  (b) Encode vector amplitudes into simulated Qubits         |
   |  (c) Run Quantum Phase Estimation (n precision qubits)      |
   |      ---> *INJECTS RANDOM PHYSICAL QUANTUM SHOT NOISE* <--- |
   |  (d) Measure the Qubits & Reconstruct the Dot Product       |
   +-------------------------------------------------------------+
       |
       v
=============================================================================
[ PART 4: INFERENCE ENGINE (NUTS MCMC OPTIMIZER) ]
   +-------------------------------------------------------------+
   | Evaluate Likelihood: Probability of Y given Output          |
   |                                                             |
   | Gradient Calculation needed?                                |
   | ---> JAX Custom JVP intercepts the non-differentiable step  |
   | ---> Calculates exact Forward-Mode Derivatives via Quantum  |
   |                                                             |
   | NUTS Sampler uses gradients to update U and V matrices      |
   +-------------------------------------------------------------+
       |
       v
=============================================================================
[ PART 5: OUTPUT -> THE POSTERIOR ENSEMBLE ]
   Produces thousands of optimal weight samples: { W_1, W_2, ..., W_2000 }
   
   For final Test Data Prediction: 
   Run Test Data through ALL 2000 sampled weights to generate:
   ---> Mean Prediction (The actual answer)
   ---> Variance / Spread (The Uncertainty & Confidence Interval)
=============================================================================
```

### How the Architecture Flows:
* **The Classical Head (Part 1 & 2):** The architecture starts on a normal CPU/GPU. It prepares the data and sets up the statistical "priors" (the low-rank U and V matrices). It expects to find a distribution of weights, not a single exact number.
* **The Quantum Core (Part 3):** Whenever the network needs to multiply data by the weights, it hands the numbers over to the Quantum Circuit (the QPE algorithm). The quantum circuit does the heavy math and hands back a noisy answer.
* **The Bayesian Brain (Part 4):** The classical MCMC optimizer looks at the noisy answer. Because it is a Bayesian system, it doesn't crash from the noise. It uses custom JAX derivatives to smoothly update its beliefs about what the "best" probability distribution of weights should be.
* **The Ensemble Tail (Part 5):** The system finalizes its training and outputs a collection of thousands of valid weight matrices (the Posterior). To make a final guess on new data, it runs the data through all thousands of matrices and averages the answers together to give you a highly confident, uncertainty-aware prediction!

---

## 3. The Core QBNN Novelty (Eliminating the Median-Evaluation Loop)

Traditional quantum algorithms try to fix hardware noise by wrapping every calculation in a "median-evaluation loop" — repeating the quantum circuit 30 to 50 times to find an average. This creates a massive `log(1/Delta)` runtime penalty and completely destroys the quantum speed advantage.

Our true novelty is **eliminating this median loop entirely.**

Instead of a standard neural network, we use a Bayesian Neural Network trained with a No-U-Turn Sampler (NUTS). Because quantum hardware noise has a zero-mean property, our Bayesian sampler naturally absorbs the single-shot noise as statistical exploration jitter. This allows us to execute the quantum circuit **just once per sample** while preserving 100% of the quantum speedup!
