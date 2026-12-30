<div align="center">

# 🧬 EmergenceLab v6

### Decentralized Belief Emergence • Noisy Local Evidence • Information Theory

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
<img src="https://img.shields.io/badge/Flask-SocketIO-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask-SocketIO"/>
<img src="https://img.shields.io/badge/Docker-Reproducible-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"/>
<img src="https://img.shields.io/badge/Render-Live%20Demo-46E3B7?style=for-the-badge&logo=render&logoColor=black" alt="Render"/>

<img src="https://img.shields.io/badge/Tests-4%20Passing-00C853?style=flat-square" alt="Tests"/>
<img src="https://img.shields.io/badge/Model-Bayesian%20Beliefs-7C4DFF?style=flat-square" alt="Bayesian beliefs"/>
<img src="https://img.shields.io/badge/Benchmark-20%20Seeds-FF6D00?style=flat-square" alt="Benchmark"/>
<img src="https://img.shields.io/badge/License-MIT-white?style=flat-square" alt="MIT"/>

## Can accurate consensus emerge when nobody sees the whole truth?

**Each agent receives noisy local evidence and communicates only with graph neighbours.**

[**🎬 Open the live dashboard**](https://emergencelab.onrender.com)
·
[**📄 Read the research note**](paper/paper.md)
·
[**📊 Inspect benchmark data**](results/benchmark.csv)

*Look once, it is agreement. Look twice, accuracy is a separate question.*

</div>

---

## 🧠 Executive Overview

**EmergenceLab v6** is a reproducible multi-agent simulation of decentralized belief formation. A hidden categorical state evolves over time. Every agent maintains a probability distribution over possible states, receives an independent noisy observation, and exchanges beliefs only through a configurable communication graph.

The central distinction is deliberate:

> **Consensus is agreement. Accuracy is truth. They are related, but they are not the same.**

Entropy, pairwise KL divergence, mutual information, accuracy, consensus, and connectivity are computed from the actual agent beliefs and graph. Dashboard metrics are not independently sampled.

This is an information-theoretic simulation, not a neural-network project. It does not claim PyTorch training.

| 👁️ First look | 🔁 Second look |
|---|---|
| Agents converge | Are they converging on the true state? |
| Entropy falls | Is certainty earned or merely shared? |
| Consensus rises | Communication reduced disagreement; evidence still decides truth |

---

## 🔬 What Is Real in v6

| Component | Implementation |
|---|---|
| 🌍 Hidden world | Categorical state with rare transitions |
| 🤖 Agents | Probability distributions over states |
| 📡 Evidence | Independent noisy local observations |
| 🕸️ Communication | Isolated, ring, star, or complete graph |
| 🧮 Belief update | Log-linear Bayesian/social update |
| 🌊 Adaptation | Forgetting toward uniform prevents irreversible lock-in |
| 📐 Metrics | Entropy, KL, mutual information, accuracy, consensus, connectivity |
| 🎲 Reproducibility | Explicit random seeds |
| ✅ Validation | Unit tests and multi-seed benchmark |

---

## 📐 The Model

For agent $i$, observation $o_i$, neighbour set $N(i)$, and coupling $\alpha$:

$$
\log b_i^{t+1} \propto
(1-\alpha)\left[\log b_i^t + w\log P(o_i\mid s)\right]
+
\alpha\frac{1}{|N(i)|}\sum_{j\in N(i)}\log b_j^t
$$

Here, $b_i$ is **the belief of agent $i$**: its probability distribution over the possible hidden states.

The result is normalized, then mixed slightly toward the uniform distribution. That forgetting step lets agents recover after the hidden state changes instead of remaining trapped by old certainty.

### 📊 Reading the Metrics

| Metric | What it reveals |
|---|---|
| **Entropy** | Uncertainty inside beliefs |
| **Pairwise KL divergence** | Disagreement between agents |
| **Mutual information** | Shared information structure |
| **Accuracy** | Fraction whose most probable state is the true state |
| **Consensus** | Fraction agreeing with the modal agent decision |
| **Connectivity** | Structural density of the communication graph |

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["Hidden state"] --> B["Noisy local observations"]
    B --> C["Agent beliefs"]
    C --> D["Neighbour exchange"]
    D --> C
    C --> E["Entropy, KL and mutual information"]
    C --> F["Accuracy and consensus"]
    E --> G["Atomic JSON state"]
    F --> G
    G --> H["Flask-SocketIO server"]
    H --> I["Live dashboard"]
    I --> J["Topology, noise and coupling controls"]
    J --> C
```

The simulation process and web process are separated. The trainer atomically publishes live state; the dashboard watches that state and streams it to the browser. Public experiment controls are bounded and rate-limited.

---

## 🎛️ Live Experiment Controls

From the dashboard, visitors can restart the simulation with:

| Control | Range |
|---|---|
| **Topology** | Isolated, ring, star, complete |
| **Noise** | `0.00` to `0.80` |
| **Coupling** | `0.00` to `0.90` |

### 🧪 Three Experiments Worth Trying

| Experiment | Settings | What to watch |
|---|---|---|
| **Alone in the noise** | Isolated, high noise | KL stays comparatively high |
| **The detour through neighbours** | Complete, same noise | KL falls and consensus rises |
| **Agreement is not truth** | Any connected topology | Consensus and accuracy move as separate quantities |

Try `isolated` at high noise, then `complete` with the same noise. Watch KL fall and consensus rise while accuracy remains a separate question.

---

## 📊 Benchmark

The included benchmark runs:

- **20 seeds**
- **3 noise levels**
- **4 communication conditions**
- **300 steps per trial**

Representative result at noise `0.55`:

| Condition | Tail consensus | Mean pairwise KL | Accuracy |
|---|---:|---:|---:|
| Isolated | ≈ 0.988 | ≈ 0.112 | ≈ 0.976–0.979 |
| Connected | ≈ 0.996–0.997 | ≈ 0.014–0.017 | ≈ 0.976–0.979 |

Communication strongly reduces disagreement. It does not magically create truth.

Full data: [`results/benchmark.csv`](results/benchmark.csv)

---

## ✨ Feature Matrix

| Feature | v6 behaviour |
|---|---|
| 🎬 Live dashboard | Real-time beliefs and information-theoretic metrics |
| 🕸️ Graph topologies | Isolated, ring, star, complete |
| 🎚️ Public controls | Bounded topology, noise, and coupling |
| 🛡️ Control safety | Rate-limited experiment restarts |
| 💾 State handoff | Atomic JSON publication between processes |
| ❤️ Health check | `GET /health` returns service status and version |
| 🐳 Deployment | Docker image on Render |
| 🎲 Reproducibility | Explicit seeds and benchmark CSV |

---

## 🚀 Run It

### 1️⃣ Install and launch

```bash
pip install -r requirements.txt
python run.py
```

Open <http://localhost:5000>.

### 2️⃣ Configure the experiment

Optional environment variables:

```text
NUM_AGENTS
NUM_STATES
NOISE_LEVEL
COUPLING_ALPHA
TOPOLOGY
SEED
PORT
```

### 3️⃣ Verify

```bash
pip install -r requirements-dev.txt
pytest -q
python -m experiments.benchmark
```

Health endpoint:

```text
GET /health
```

---

## ☁️ Deployment

Render builds the Docker image described by `render.yaml` and serves the Flask-SocketIO dashboard. A separate process advances the simulation and atomically publishes `results/live_dashboard.json`.

The public demo uses Render's free plan. Free services may sleep after inactivity, so the first visit can take longer while the service wakes. An external cron ping to `/health` can reduce cold-start delay for portfolio demos; it is not part of the scientific model.

**Live demo:** <https://emergencelab.onrender.com>

---

## 🗂️ Repository Structure

```text
EmergenceLab/
├── simulation/
│   ├── model.py              # Decentralized belief model and metrics
│   └── trainer.py            # Live simulation publisher
├── visualization/
│   ├── websocket.py          # Flask-SocketIO server and bounded controls
│   └── templates/index.html  # Real-time dashboard
├── experiments/
│   └── benchmark.py          # Reproducible communication ablation
├── tests/
│   └── test_model.py         # Probability, seed, metric, topology tests
├── paper/
│   ├── paper.md              # Research note
│   └── figures/              # Generated figures
├── results/
│   └── benchmark.csv         # Benchmark output
├── Dockerfile
├── render.yaml
└── run.py
```

---

## 🎯 Scope

EmergenceLab is a focused model of decentralized belief formation: synthetic observations, explicit graph communication, and measurable consensus dynamics.

---

<div align="center">

### 👤 Author

**Ahmed Zarai**  
Electrical & Computer Engineer — computer vision, robotics perception, real-time systems.

*Curiosity, measured carefully.*

**License:** MIT — see [`LICENSE.txt`](LICENSE.txt).

</div>
