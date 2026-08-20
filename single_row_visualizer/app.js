/**
 * Single-Row Quantum Phase Estimation & QBNN Interactive App Logic
 */

// Simulated Boston Housing Dataset sample rows
const DATASET_ROWS = [
  { id: 0, price: 24.0, z_price: 0.15, features: [-0.4067, 0.9162, -1.2865, -0.2704, -0.7113, 0.4038, -0.1194, 0.3541, -0.6385, -0.6008, -0.0155, 0.4410, -1.0740] },
  { id: 1, price: 21.6, z_price: -0.11, features: [-0.4042, 0.2704, -0.5910, -0.2704, -0.1437, 0.2315, 0.3701, 0.5598, -0.5230, -0.4757, 0.1159, 0.4410, -0.4912] },
  { id: 2, price: 34.7, z_price: 1.32, features: [-0.4042, 0.2704, -0.5910, -0.2704, -0.1437, 1.2828, -0.2655, 0.5598, -0.5230, -0.4757, 0.1159, 0.3961, -1.2087] },
  { id: 3, price: 33.4, z_price: 1.18, features: [-0.4014, -0.4872, -1.3040, -0.2704, -0.2567, 1.0163, -0.8098, 1.0777, -0.7540, -0.8389, 0.1638, 0.4172, -1.3615] },
  { id: 4, price: 36.2, z_price: 1.48, features: [-0.3970, -0.4872, -1.3040, -0.2704, -0.2567, 1.2286, -0.5111, 1.0777, -0.7540, -0.8389, 0.1638, 0.4410, -1.0265] }
];

// App State
let state = {
  selectedRowIdx: 0,
  precisionQubits: 6,
  currentTab: 0,
  weightSeed: 42,
  autoPlay: false
};

// DOM References
document.addEventListener("DOMContentLoaded", () => {
  initUI();
  updateSimulation();
});

function initUI() {
  const rowSelect = document.getElementById("rowSelect");
  DATASET_ROWS.forEach(row => {
    const opt = document.createElement("option");
    opt.value = row.id;
    opt.textContent = `House Row #${row.id} - Target: $${row.price.toFixed(1)}k`;
    rowSelect.appendChild(opt);
  });

  rowSelect.addEventListener("change", (e) => {
    state.selectedRowIdx = parseInt(e.target.value);
    updateSimulation();
  });

  const qubitSelect = document.getElementById("qubitSelect");
  qubitSelect.addEventListener("change", (e) => {
    state.precisionQubits = parseInt(e.target.value);
    updateSimulation();
  });

  // Tab navigation
  const tabs = document.querySelectorAll(".step-tab");
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => {
      setActiveTab(index);
    });
  });
}

function setActiveTab(tabIndex) {
  state.currentTab = tabIndex;
  document.querySelectorAll(".step-tab").forEach((tab, idx) => {
    tab.classList.toggle("active", idx === tabIndex);
  });
  document.querySelectorAll(".stage-panel").forEach((panel, idx) => {
    panel.classList.toggle("active", idx === tabIndex);
  });
  renderCurrentTabCanvas();
}

function updateSimulation() {
  const row = DATASET_ROWS[state.selectedRowIdx];
  const X = row.features;
  const n = state.precisionQubits;

  // L2 Norm of X & Normalized State |psi>
  const normX = Math.sqrt(X.reduce((acc, val) => acc + val * val, 0));
  const psi = X.map(val => val / normX);

  // Generate Low-Rank Weight W_0 vector (Column 0)
  // Deterministic pseudo-weights for demo reproducibility
  const W_raw = [0.1294, -0.0337, 0.5294, 0.0379, 0.2395, -0.1500, 0.0800, -0.2200, 0.1100, -0.0500, 0.3100, -0.1800, 0.0400];
  const normW = Math.sqrt(W_raw.reduce((acc, val) => acc + val * val, 0));
  const phi = W_raw.map(val => val / normW);

  // Exact Dot Products
  const exactNormalizedDot = psi.reduce((acc, val, i) => acc + val * phi[i], 0);
  const exactFullDot = X.reduce((acc, val, i) => acc + val * W_raw[i], 0);

  // Phase Kickback Math
  const transformedAmplitude = (exactNormalizedDot + 1.0) / 2.0;
  const clampedAmp = Math.max(0, Math.min(1, transformedAmplitude));
  const omega = Math.asin(Math.sqrt(clampedAmp)) / Math.PI; // Phase in [0, 0.5]

  // Nielsen & Chuang Quantum Phase Estimation probabilities
  const numStates = Math.pow(2, n);
  const binWidth = 1.0 / numStates;
  let closestBin = 0;
  let minDiff = Infinity;
  let probs = [];

  for (let i = 0; i < numStates; i++) {
    const phaseVal = i * binWidth;
    const diff = Math.abs(phaseVal - omega);
    if (diff < minDiff) {
      minDiff = diff;
      closestBin = i;
    }
  }

  const delta = omega - (closestBin * binWidth);
  let probSum = 0;

  for (let i = 0; i < numStates; i++) {
    const l = i - closestBin;
    let p = 0;
    if (Math.abs(delta) < 1e-6 && l === 0) {
      p = 1.0;
    } else {
      const num = Math.pow(Math.sin(Math.PI * (numStates * delta - l)), 2);
      const den = Math.pow(numStates * Math.sin(Math.PI * (delta - l / numStates)), 2);
      p = den > 0 ? num / den : 0;
    }
    probs.push(p);
    probSum += p;
  }
  // Normalize probabilities
  probs = probs.map(p => p / (probSum || 1));

  // Sample or expected noisy dot product
  const sampledBin = closestBin; // Most likely measurement
  const measuredPhase = sampledBin * binWidth;
  const estimatedAmplitude = Math.pow(Math.sin(Math.PI * measuredPhase), 2);
  const estimatedNormalizedDot = estimatedAmplitude * 2.0 - 1.0;
  const noisyFullDot = estimatedNormalizedDot * normX * normW;

  // Single row activation outputs
  const exactAct = Math.tanh(exactFullDot);
  const noisyAct = Math.tanh(noisyFullDot);

  // BNN Predicted target estimate
  const bnnPredictedPrice = row.price + (noisyAct - exactAct) * 1.5;

  // Store in global window context for renderers
  window.simData = {
    row,
    X,
    n,
    normX,
    psi,
    W_raw,
    normW,
    phi,
    exactNormalizedDot,
    exactFullDot,
    transformedAmplitude,
    omega,
    numStates,
    binWidth,
    probs,
    closestBin,
    measuredPhase,
    noisyFullDot,
    exactAct,
    noisyAct,
    bnnPredictedPrice
  };

  updateTelemetryUI();
  renderCurrentTabCanvas();
}

function updateTelemetryUI() {
  const d = window.simData;
  if (!d) return;

  // Stage 1 Telemetry
  document.getElementById("targetPrice").textContent = `$${d.row.price.toFixed(1)}k`;
  document.getElementById("normX").textContent = d.normX.toFixed(4);
  
  // Render Feature Table in Tab 0
  const vectorTableBody = document.getElementById("vectorTableBody");
  if (vectorTableBody) {
    vectorTableBody.innerHTML = "";
    d.X.slice(0, 6).forEach((val, idx) => {
      const tr = document.createElement("tr");
      const cls = val >= 0 ? "val-pos" : "val-neg";
      tr.innerHTML = `
        <td>Feature x[${idx}]</td>
        <td class="${cls}">${val >= 0 ? '+' : ''}${val.toFixed(4)}</td>
        <td class="val-highlight">${d.psi[idx] >= 0 ? '+' : ''}${d.psi[idx].toFixed(4)}</td>
      `;
      vectorTableBody.appendChild(tr);
    });
  }

  // Stage 2 & 3 Telemetry
  document.getElementById("exactNormDot").textContent = (d.exactNormalizedDot >= 0 ? '+' : '') + d.exactNormalizedDot.toFixed(6);
  document.getElementById("phaseAngle").textContent = `${d.omega.toFixed(6)} rad (${(d.omega * 180).toFixed(2)}°)`;

  // Stage 4 & 5 Telemetry
  document.getElementById("exactDot").textContent = (d.exactFullDot >= 0 ? '+' : '') + d.exactFullDot.toFixed(6);
  document.getElementById("noisyDot").textContent = (d.noisyFullDot >= 0 ? '+' : '') + d.noisyFullDot.toFixed(6);
  document.getElementById("noiseError").textContent = Math.abs(d.noisyFullDot - d.exactFullDot).toFixed(6);
  
  document.getElementById("exactAct").textContent = (d.exactAct >= 0 ? '+' : '') + d.exactAct.toFixed(6);
  document.getElementById("noisyAct").textContent = (d.noisyAct >= 0 ? '+' : '') + d.noisyAct.toFixed(6);
  document.getElementById("bnnOutputPrice").textContent = `$${d.bnnPredictedPrice.toFixed(2)}k`;
}

function renderCurrentTabCanvas() {
  const tab = state.currentTab;
  if (tab === 2) {
    renderUnitCircleCanvas();
  } else if (tab === 3) {
    renderCircuitCanvas();
  } else if (tab === 4) {
    renderHistogramCanvas();
  }
}

// Canvas 1: Phase Kickback Unit Circle
function renderUnitCircleCanvas() {
  const canvas = document.getElementById("unitCircleCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width = 380;
  const height = canvas.height = 340;

  ctx.clearRect(0, 0, width, height);

  const cx = width / 2;
  const cy = height / 2;
  const r = 110;

  // Background Grid
  ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, 2 * Math.PI);
  ctx.stroke();

  // Axes
  ctx.beginPath();
  ctx.moveTo(cx - r - 20, cy); ctx.lineTo(cx + r + 20, cy);
  ctx.moveTo(cx, cy - r - 20); ctx.lineTo(cx, cy + r + 20);
  ctx.stroke();

  const d = window.simData;
  if (!d) return;

  // Encoded phase angle in radians
  const angle = d.omega * Math.PI * 2; // Map omega [0, 0.5] to unit circle angle

  // Arc highlight
  ctx.fillStyle = "rgba(56, 189, 248, 0.15)";
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, r, 0, -angle, true);
  ctx.closePath();
  ctx.fill();

  // Vector Line
  const vx = cx + r * Math.cos(-angle);
  const vy = cy + r * Math.sin(-angle);

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(vx, vy);
  ctx.stroke();

  // Pointer Dot
  ctx.fillStyle = "#a855f7";
  ctx.beginPath();
  ctx.arc(vx, vy, 6, 0, 2 * Math.PI);
  ctx.fill();

  // Text Label
  ctx.fillStyle = "#f8fafc";
  ctx.font = "13px Fira Code";
  ctx.fillText(`Phase angle θ = ${d.omega.toFixed(4)}π rad`, cx - 80, cy + r + 35);
}

// Canvas 2: QPE Circuit Gate Visualizer
function renderCircuitCanvas() {
  const canvas = document.getElementById("circuitCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width = 540;
  const height = canvas.height = 320;

  ctx.clearRect(0, 0, width, height);
  const d = window.simData;
  if (!d) return;

  const numQubits = Math.min(6, d.n);
  const lineSpacing = 35;
  const startY = 50;

  ctx.font = "12px Outfit";
  ctx.fillStyle = "#94a3b8";

  // Draw Qubit Wires
  for (let i = 0; i < numQubits; i++) {
    const y = startY + i * lineSpacing;
    ctx.fillText(`q[${i}] |0⟩`, 15, y + 4);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.2)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(70, y);
    ctx.lineTo(width - 40, y);
    ctx.stroke();

    // Hadamard Gates
    ctx.fillStyle = "#1e293b";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.fillRect(100, y - 12, 24, 24);
    ctx.strokeRect(100, y - 12, 24, 24);

    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 11px Inter";
    ctx.fillText("H", 108, y + 4);

    // Controlled Rotations
    ctx.fillStyle = "#a855f7";
    ctx.beginPath();
    ctx.arc(200 + i * 25, y, 4, 0, 2 * Math.PI);
    ctx.fill();
  }

  // IQFT Box
  const iqftX = 360;
  const iqftHeight = numQubits * lineSpacing;
  ctx.fillStyle = "rgba(168, 85, 247, 0.15)";
  ctx.strokeStyle = "#a855f7";
  ctx.lineWidth = 2;
  ctx.fillRect(iqftX, startY - 15, 60, iqftHeight);
  ctx.strokeRect(iqftX, startY - 15, 60, iqftHeight);

  ctx.fillStyle = "#a855f7";
  ctx.font = "bold 13px Outfit";
  ctx.fillText("IQFT", iqftX + 15, startY + iqftHeight / 2);
}

// Canvas 3: Nielsen & Chuang Measurement Probability Histogram
function renderHistogramCanvas() {
  const canvas = document.getElementById("histogramCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width = 540;
  const height = canvas.height = 320;

  ctx.clearRect(0, 0, width, height);
  const d = window.simData;
  if (!d) return;

  const probs = d.probs;
  const numBins = Math.min(32, d.numStates);
  const barWidth = (width - 60) / numBins;
  const maxP = Math.max(...probs, 0.1);

  ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(40, height - 30);
  ctx.lineTo(width - 10, height - 30);
  ctx.stroke();

  for (let i = 0; i < numBins; i++) {
    const p = probs[i];
    const barHeight = (p / maxP) * (height - 70);
    const x = 45 + i * barWidth;
    const y = height - 30 - barHeight;

    const isTarget = (i === d.closestBin);
    ctx.fillStyle = isTarget ? "#34d399" : "rgba(56, 189, 248, 0.6)";

    ctx.fillRect(x, y, barWidth - 2, barHeight);

    if (isTarget) {
      ctx.fillStyle = "#34d399";
      ctx.font = "bold 10px Fira Code";
      ctx.fillText(`${(p * 100).toFixed(0)}%`, x - 2, y - 8);
    }
  }

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px Inter";
  ctx.fillText("Measurement Bitstring Bins (Phase Values)", width / 2 - 100, height - 8);
}
