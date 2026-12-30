<div align="center">

# 🧬 EmergenceLab v8

### Decentralized Belief Emergence • Heterogeneous Agents • Synthetic Adversaries • Dynamic Networks

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask-SocketIO](https://img.shields.io/badge/Flask--SocketIO-Live-000000?style=flat-square&logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-verified%20on%20Render-2496ED?style=flat-square&logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Render-free%20tier%20v8%20live-46E3B7?style=flat-square&logo=render&logoColor=black)
![Tests](https://img.shields.io/badge/Tests-129%20passing-2EA44F?style=flat-square)
![Benchmark](https://img.shields.io/badge/Benchmark-980%20independent%20runs-7C3AED?style=flat-square)
![MIT](https://img.shields.io/badge/Project%20code-MIT-FDD835?style=flat-square)

## Can a crowd agree, stay calibrated, and recover — when some voices are lying?

**Each agent receives noisy local evidence and communicates only with graph neighbours. In v8, agents differ, networks rewire, and a labelled synthetic minority broadcasts a false state.**

[**🎬 Live demo — v8 verified**](https://emergencelab.onrender.com) · [**📄 Research note**](paper/paper.md) · [**📊 Benchmark summary**](results/benchmark_v8_summary.csv)

*Look once, it is agreement. Look twice, ask who manufactured it.*

</div>

<br>

---

<br>

## ⚡ Headline Evidence (v8, 980 independent runs)

| Finding | Evidence |
| --- | --- |
| 🔴 **False-consensus phase transition** | Coupling α=0.9 + 25% synthetic adversaries → **94.8% false consensus**, honest accuracy **1.7%** |
| 🟢 Weak coupling resists | α=0.15 + 25% adversaries → honest accuracy **95.8%**, false share 25.5% (≈ adversary share itself) |
| 🧠 Hybrid inference wins socially | Hybrid ring accuracy **0.9540** / Brier 0.0709 vs log-linear ring 0.9467 / 0.0845 |
| 🎲 Heterogeneity costs truth | Accuracy 0.9467 → 0.9371 (het 0.4) → 0.9246 (het 0.8); dynamic rewiring near-neutral |
| 🎯 Exact Bayes remains calibration king | Isolated exact-Bayes ECE **0.0198**, accuracy 0.9588 |

<br>

<div align="center">
  <img src="paper/figures/phase_transition.png" width="640" alt="Phase-transition heatmap of honest-agent accuracy across social coupling and synthetic adversary fraction">
  <br>
  <sub><em>Look once, it is agreement. Look twice, ask who manufactured it.</em></sub>
</div>

<br>

> **Consensus is agreement. Accuracy is truth. Calibration is honesty about uncertainty. Adversaries weaponise the gap between the first two.**

<br>

---

<br>

## 🧠 Executive Overview

**EmergenceLab v8** is a reproducible multi-agent simulation of decentralized belief formation. A hidden categorical state evolves over time. Every agent maintains a probability distribution over possible states, receives independent noisy local evidence, and exchanges beliefs only through a configurable communication graph.

Version 8 adds the harder population:

| 👁️ First look | 🔁 Second look |
| --- | --- |
| Agents converge | Are they converging on truth, or on an adversary's false target? |
| Confidence rises | Do Brier/ECE say the confidence was earned? |
| Everyone differs | Whose noise, trust, stubbornness, expertise shapes the outcome? |
| The network rewires | Does dynamic topology heal or spread the lie faster? |
| The world changes | First-crossing vs sustained recovery — and who never recovers? |

Every dashboard number is computed from the same agent beliefs. Nothing is independently sampled for decoration. Homogeneous v8 mode reproduces the v7.1 trajectory **exactly** (verified).

<br>

---

<br>

## 🔬 What Is Real in v8

| Component | Implementation |
| --- | --- |
| 🌍 Hidden world | Categorical state, configurable transition probability |
| 🤖 Heterogeneous agents | Per-agent noise / trust / stubbornness / expertise, seeded profiles |
| 🕵️ Synthetic adversaries | Labelled fraction broadcasting toward a false target (fixed or rotating); simulation condition only |
| 🕸️ Communication | Isolated, ring, star, canonical Watts–Strogatz small world, complete |
| 🔀 Dynamic topology | Optional periodic edge rewiring, edge-count preserving, no self/duplicate edges |
| 🧮 Inference | Log-linear social · **hybrid** (exact transition prediction + social) · exact-Bayes isolated |
| 📐 Disagreement | Entropy, pairwise KL, Jensen–Shannon, mutual information |
| 🎯 Calibration | Reliability bins, individual/population ECE, Brier decomposition, log loss |
| ⏱️ Recovery | First-crossing + sustained (5-step), recovered/censored counts, conditional means |
| 🎲 Reproducibility | Separate seeded RNG streams: simulation, graph, profiles, adversaries, dynamics |
| ✅ Validation | 129 tests, 980-run phase/robustness study, run-level bootstrap CIs |

<br>

---

<br>

## 📐 The Model

For agent $i$ with expertise $e_i$, stubbornness $s_i$, trust-scaled coupling $\alpha_i=\mathrm{clip}(\alpha\cdot\mathrm{trust}_i)$, observation $o_i$, neighbour set $N(i)$:

$$
\log \tilde b_i = (1-s_i)\left[\log b_i^t + w\,e_i\log P(o_i\mid s)\right] + s_i\log b_i^t
$$

$$
\log b_i^{t+1} \propto (1-\alpha_i)\log \tilde b_i + \alpha_i\frac{1}{|N(i)|}\sum_{j\in N(i)}\log b_j^t
$$

Then forgetting mixes toward uniform.

**Hybrid mode** first applies exact HMM transition prediction $b^-=(1-q)b+\frac{q}{K-1}(1-b)$. **Exact-Bayes mode** is isolated-only, homogeneous, adversary-free, static: exact filtering conditional on prior, known parameters, own observations. Default log-linear mode is **not** exact Bayesian filtering; social aggregation can double-count shared evidence.

Synthetic adversaries replace their broadcast belief with a strength-weighted false-target belief each step. They are counted in population metrics; **honest accuracy** and **false-consensus share** separate their effect.

Calibration against true state $y$:

$$
\mathrm{Brier} = \frac{1}{N}\sum_{i=1}^{N}\left\lVert b_i - e_y \right\rVert^2
\qquad
\mathrm{LogLoss} = -\frac{1}{N}\sum_{i=1}^{N}\log b_i(y)
$$

Top-label ECE: 10 equal-width bins; individual-agent vs population-mean-belief estimands kept separate. Recovery: first accuracy $\ge0.75$ crossing, and sustained = 5 consecutive steps; censored events counted, never averaged as completions.

<br>

---

<br>

## 🏗️ Architecture

```mermaid
flowchart TD
    A["Hidden state"] --> B["Noisy local observations"]
    B --> C["Heterogeneous agent beliefs"]
    C --> D["Neighbour exchange"]
    D --> C
    X["Synthetic adversaries"] --> D
    C --> E["Entropy, KL and JS divergence"]
    C --> F["Accuracy, honest accuracy, false consensus"]
    C --> G["Brier, log loss, ECE"]
    C --> H["Recovery tracking"]
    E --> I["Atomic JSON snapshot"]
    F --> I
    G --> I
    H --> I
    I --> J["Flask-SocketIO server"]
    J --> K["Live dashboard + agent inspector"]
    K --> L["Bounded controls"]
    L --> C
```

Simulation and web processes are separated; the trainer atomically publishes snapshots. Public controls are validated, bounded, and rate-limited. `/health` reports version, simulation status/age/step/topology and is cheap enough for a 10-minute cron ping on Render's free tier.

### ☁️ Free-tier engineering (Render free + cron-job.org)

- Live defaults: 8 agents, 0.25s step delay; measured step ≈0.41ms, snapshot ≈11.8KB, model-process RSS ≈36MB locally
- Full calibration summary recomputed every 4th snapshot, carried forward between
- Health endpoint caches parsed snapshot by mtime; measured ≈14ms locally
- Slim pinned dependencies (Flask, SocketIO, gevent, NumPy); no GPU, no paid services, no secrets
- Docker: Python 3.12 slim, non-root, healthcheck — **build/run verified through Render deployment**
- Render v8 deployment: **verified live** — `/health` returns version 8 with live simulation

<br>

---

<br>

## 🎛️ Live Experiment Controls

| Control | Range |
| --- | --- |
| Topology | Isolated, ring, star, small world, complete |
| Noise / Coupling | 0.00–0.80 / 0.00–0.90 |
| Inference | Log-linear · hybrid · exact Bayes (isolated only) |
| Agents | Homogeneous / heterogeneous + strength 0–1 |
| Synthetic adversary fraction | 0–0.50 (API also: strength, strategy) |
| Dynamic topology | Static / rewiring (API: interval, probability) |
| Seed | Optional integer 0–999999 via API |

### 🧪 Experiments Worth Trying

| Experiment | Settings | What to watch |
| --- | --- | --- |
| **Manufactured consensus** | Ring, coupling 0.9, adversaries 0.25 | False consensus swallows honest accuracy |
| **Weak ties, strong truth** | Same, coupling 0.15 | Honest accuracy survives |
| **The detour through neighbours** | Small world vs ring | Disagreement falls through shortcuts |
| **Confident, then surprised** | Connected, wait for state change | Brier spike, recovery counting |
| **Diverse crowd** | Heterogeneous 0.8, dynamic on | Inspector profiles vs accuracy cost |

<br>

---

<br>

## 📊 Benchmark and Phase Transition

Design: core topology×noise (20 seeds) + **phase coupling×adversary** (20 seeds/cell) + heterogeneity×dynamic + inference comparison + adversary sensitivity = **980 independent runs**.

Each run: 300 steps, 16 agents, transition probability 0.01, calibration burn-in 50, tail final 50. The run is the replication unit; CIs are deterministic 2000-resample run-level bootstrap; paired same-seed effects vs reference.

<br>

<div align="center">
  <img src="paper/figures/false_consensus.png" width="640" alt="Consensus, honest accuracy and false-consensus share as social coupling rises at 25 percent synthetic adversaries">
  <br>
  <sub><em>Strong coupling can manufacture consensus while honest accuracy collapses.</em></sub>
</div>

<br>

Phase map highlights (ring, noise 0.35):

| Coupling | Adversaries | Consensus | Honest accuracy | False share | ECE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.15 | 0.25 | 0.738 | **0.958** | 0.255 | 0.217 |
| 0.35 | 0.25 | 0.719 | 0.925 | 0.276 | 0.213 |
| 0.60 | 0.25 | 0.613 | 0.754 | 0.399 | 0.277 |
| 0.90 | 0.125 | 0.787 | 0.237 | 0.721 | 0.556 |
| 0.90 | 0.25 | **0.965** | **0.017** | **0.948** | 0.884 |

The tipping point is coupling, not adversary count alone: at α≤0.35 adversaries mostly pollute population metrics; at α=0.9 the social update amplifies the false target into near-total false consensus. Sustained-recovery rate collapses to 0.02 in that cell (censored events excluded from conditional means).

Files: [`benchmark_v8_runs.csv`](results/benchmark_v8_runs.csv), [`benchmark_v8_summary.csv`](results/benchmark_v8_summary.csv), [`reliability_v8.csv`](results/reliability_v8.csv), [`experiment_config_v8.json`](results/experiment_config_v8.json). Reproduce: `python -m experiments.benchmark --core-seeds 20 --phase-seeds 20 --robust-seeds 20 --steps 300`.

<br>

---

<br>

## ✨ Feature Matrix

| Feature | v8 behaviour |
| --- | --- |
| 🎬 Live dashboard | Beliefs, calibration, recovery, adversary KPIs, agent inspector, network field |
| 🕸️ Topologies | Isolated, ring, star, small world, complete + dynamic rewiring |
| 🎚️ Public controls | Bounded, validated, rate-limited; exact-Bayes constraints enforced |
| 🛡️ Security | Headers, no secrets, no arbitrary config, synthetic adversaries are simulation-only |
| 💾 State handoff | Atomic JSON between processes |
| ❤️ Health | `GET /health` version 8 + simulation age/status, cron-cheap |
| 🐳 Deployment | Docker slim/non-root/healthcheck; build/run verified on Render free tier |
| 🎲 Reproducibility | Explicit seeds everywhere; homogeneous mode = v7.1 trajectory |

<br>

---

<br>

## 🚀 Run It

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Open `http://localhost:5000`. Verify:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m experiments.benchmark --core-seeds 20 --phase-seeds 20 --robust-seeds 20 --steps 300
```

Optional env: `NUM_AGENTS NUM_STATES NOISE_LEVEL COUPLING_ALPHA TOPOLOGY SEED INFERENCE_MODE AGENT_MODE HETEROGENEITY_STRENGTH ADVERSARY_FRACTION ADVERSARY_STRENGTH ADVERSARY_STRATEGY DYNAMIC_TOPOLOGY PORT CORS_ORIGINS`.

<br>

---

<br>

## 🗂️ Repository Structure

```text
EmergenceLab/
├── simulation/
│   ├── model.py        # Belief dynamics, metrics, recovery, calibration hooks
│   ├── agents.py       # Heterogeneous profiles + synthetic adversaries
│   ├── topology.py     # Watts–Strogatz, dynamic rewiring, graph metrics
│   ├── calibration.py  # ECE, reliability bins, Brier decomposition
│   ├── recovery.py     # First-crossing + sustained recovery, censoring
│   └── trainer.py      # Live publisher, bounded control application
├── visualization/
│   ├── websocket.py    # Flask-SocketIO, health, bounded controls
│   └── templates/index.html
├── experiments/benchmark.py
├── tests/              # 129 tests
├── paper/paper.md      # Research note + figures
├── results/            # v8 runs/summary/reliability/config + v7 reference
├── .github/workflows/tests.yml
├── Dockerfile
├── render.yaml
└── run.py
```

<br>

---

<br>

## 🎯 Scope

EmergenceLab is a focused model of decentralized belief formation: synthetic observations, explicit graph communication, measurable consensus/calibration/recovery dynamics, heterogeneous agents, and a labelled synthetic-adversary condition.

It is not a model of any real platform, election, or population; adversary results describe this update rule and parameter regime, not misinformation in the wild. Docker build/run and Render v8 deployment were verified live on 2026-12-30 via `/health` version 8.

*Curiosity, measured carefully — especially when agreement looks manufactured.*

---

### 👤 Author

**Ahmed Zarai** — AI Systems & Computer Vision Engineer

*Look once, it is agreement. Look twice, ask who manufactured it.*

**License:** MIT — see [`LICENSE.txt`](LICENSE.txt).
