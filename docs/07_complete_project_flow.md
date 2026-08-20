# 🌊 Complete QBNN Project Pipeline & Flow

Below is the complete visual pipeline and operational flow of our **Quantum Bayesian Neural Network (QBNN)**.

![QBNN Architecture Diagram](../figs/qbnn_pipeline_architecture.jpg)

---

## 🖼️ High-Level System Architecture Diagram

```
==============================================================================================================
                                  PHASE 1: CLASSICAL DATA PREPROCESSING
==============================================================================================================
 [ Raw Dataset ] ──► [ Pad to 16 Values ] ──► [ Z-Score (Columns) ] ──► [ Quantum Length Norm (Rows L2) ]
 (13 Feat + 1 Bias)    (16 = 2⁴ Qubits)        (Scale Features)          (Born's Rule: Σ|a|² = 1)
==============================================================================================================
                                                        │
                                                        ▼
==============================================================================================================
                               PHASE 2: PRIOR & MEMORY COMPRESSION
==============================================================================================================
 [ Random Gaussian Guess ] ──► [ Low-Rank Factorization ] ──► [ Initial Prior U & V Weights ]
   (Uneducated Start)              (W ≈ U × V, 99% Savings)      (p(U,V) Prior Distribution)
==============================================================================================================
                                                        │
                                                        ▼
==============================================================================================================
                                 PHASE 3 & 4: THE QUANTUM BAYESIAN TRAINING LOOP
==============================================================================================================

      ┌────────────────────────────────────────────────────────────────────────────────────────┐
      │                                                                                        │
      │  ┌──────────────────────┐      ┌─────────────────────────┐      ┌───────────────────┐  │
      │  │ Amplitude Encoding   │ ───► │ Superposition (Hadamard)│ ───► │ Phase Kickback    │  │
      │  │ (4 State Qubits)     │      │ (6 Precision Qubits)    │      │ (Data × Weights)  │  │
      │  └──────────────────────┘      └─────────────────────────┘      └───────────────────┘  │
      │                                                                           │            │
      │                                                                           ▼            │
      │  ┌──────────────────────┐      ┌─────────────────────────┐      ┌───────────────────┐  │
      │  │ Log-Likelihood Score │ ◄─── │ Wave Collapse (Shot Noise)◄─── │ Inverse QFT (IQFT)│  │
      │  │ (Grading the Test)   │      │ (Measurement)           │      │ (Decode Spin)     │  │
      │  └──────────────────────┘      └─────────────────────────┘      └───────────────────┘  │
      │             │                                                                          │
      └─────────────┼──────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
      ┌──────────────────────────┐     Custom JVP Gradients     ┌──────────────────────────┐
      │   NUTS MCMC Optimizer    │ ───────────────────────────► │ Update U & V Matrices    │
      │ (No-U-Turn Sampler Loop) │ ◄─────────────────────────── │ (Sample New Weights)     │
      └──────────────────────────┘                              └──────────────────────────┘
                    │
                    │  (REPEAT LOOP EXACTLY 2,000 TIMES)
                    ▼
==============================================================================================================
                                  PHASE 5: THE POSTERIOR ENSEMBLE OUTPUT
==============================================================================================================
 [ 2,000 Optimized U/V Pairs ] ──► [ Average Prediction (Mean) ] ──► [ Uncertainty & Confidence Intervals ]
   (The Master Brain)                (High Accuracy Result)             (Variance across 2,000 samples)
==============================================================================================================
```

---

## 🎨 Interactive Mermaid Flowchart

```mermaid
graph TD
    subgraph Phase1["1. Classical Preprocessing"]
        A["Raw Data (13 Features + 1 Bias)"] --> B["Pad to 16 Features (Zero-Padding)"]
        B --> C["Z-Score Normalization (Columns)"]
        C --> D["Quantum Length Normalization (Rows L2 Norm)"]
    end

    subgraph Phase2["2. Prior & Memory Compression"]
        E["Gaussian Random Initialization"] --> F["Low-Rank Factorization W ≈ U × V"]
        F --> G["The Prior Distribution p(U, V)"]
    end

    subgraph Phase3["3. Quantum Simulation Engine (10 Qubits)"]
        D --> H["Amplitude Encoding (4 State Qubits)"]
        G --> I["Controlled-Phase Gates (U/V Weights)"]
        H & I --> J["Superposition (6 Precision Qubits - Hadamard H)"]
        J --> K["Phase Kickback (Data × Weights Recoil)"]
        K --> L["Inverse QFT (IQFT)"]
        L --> M["Measurement & Wave Collapse (Shot Noise)"]
    end

    subgraph Phase4["4. Bayesian Optimization & Posterior"]
        M --> N["Prediction ŷ"]
        N --> O["Gaussian Log-Likelihood Evaluation"]
        O --> P["Custom Forward Gradients (JVP in JAX)"]
        P --> Q["NUTS MCMC Sampler (2,000 Iterations)"]
        Q -->|Sample 2,000 U/V Sets| R["The Posterior Ensemble p(U,V|Data)"]
        R --> S["Final Output Prediction & Confidence Intervals"]
    end
```

---

## 📝 Detailed Step-by-Step Breakdown

### 1. Classical Preprocessing (Sanitizing Data)
* **Z-Score Normalization (Columns):** Scales features to zero mean and unit variance.
* **Quantum Length Normalization (Rows):** Applies L2-normalization ($\|x\|_2 = 1$) to satisfy Born's Rule so row probabilities sum to 1.0.

### 2. Amplitude Vector Encoding (Data Upload)
* Pads the 13 features + 1 bias to 16 values.
* Uses $2^4 = 16$ state amplitudes to encode 16 numbers into **4 State Qubits**.
* `jax.vmap` simulates statevector uploading across all training samples in parallel on the GPU.

### 3. The Bayesian Prior (Memory Compression)
* Low-Rank Factorization splits large weight matrix $W$ into two small matrices $U$ and $V$ ($W \approx U \cdot V$), reducing memory footprint by 99% so it fits in qubits.
* Initial uneducated guesses for $U$ and $V$ drawn from a Gaussian distribution represent **The Prior**.

### 4. Quantum Phase Estimation & Phase Kickback (Quantum Engine)
* **Superposition:** 6 Precision Qubits hit with Hadamard gates ($H^{\otimes 6}$) creating 64 parallel basis states.
* **Phase Kickback:** Controlled-Phase gates pass $U/V$ weights. Target qubits recoil, spinning the Precision Qubits' phase angles by $\theta = \text{Data} \times \text{Weights}$.
* **Inverse QFT & Measurement:** Decodes spinning angles into a 6-bit binary integer. Wave collapse occurs, generating **Shot Noise**.

### 5. Log-Likelihood Evaluation (Grading the Test)
* Evaluates noisy output prediction $\hat{y}$ against true target $y$.
* Computes Gaussian Log-Likelihood:
  $$\text{Log-Likelihood} = -\frac{1}{2}\log(2\pi \sigma^2) - \frac{(y - \hat{y})^2}{2\sigma^2}$$

### 6. Custom Forward Gradients (JVP in Google JAX)
* Wave collapse destroys standard reverse-mode Backpropagation.
* Implements custom Forward-Mode Differentiation via **Jacobian-Vector Products (JVP)** in JAX to compute exact gradients without reversing wave collapse.

### 7. NUTS Optimization & Posterior Ensemble (The Learning Loop)
* **No-U-Turn Sampler (NUTS):** Uses gradient-guided steps to efficiently explore parameter space without turning back on itself, collecting 2,000 posterior weight samples.
* **Posterior Ensemble:** Collects 2,000 optimized $(U, V)$ weight pairs.
* **Uncertainty Quantification:** Final predictions average across all 2,000 sets, providing mean output and confidence intervals.
