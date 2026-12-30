# When Agreement Outruns Truth: Coupling, Calibration, and Synthetic Adversaries in Decentralized Belief Dynamics

**Ahmed Zarai** · EmergenceLab v8 research note · 2026-12-30

> Look once, it is agreement. Look twice, ask who manufactured it.

## Abstract

We study decentralized belief formation among agents who receive noisy local
evidence about a hidden categorical state and exchange beliefs only with graph
neighbours. Building on EmergenceLab v7.1 (calibration, recovery, canonical
small-world topology), v8 adds heterogeneous agent profiles (noise, trust,
stubbornness, expertise), a labelled synthetic-adversary condition broadcasting
toward a false target state, dynamic topology rewiring, and a hybrid inference
mode (exact transition prediction plus log-linear social aggregation). 
Across 980 independent simulation runs we find a sharp false-consensus phase
transition: at social coupling α=0.9 with 25% synthetic adversaries, false
consensus reaches 94.8% and honest accuracy collapses to 1.7%, whereas at
α=0.15 the same adversary fraction leaves honest accuracy at 95.8%. Coupling strength, not adversary count alone, is the tipping variable in this model.

Heterogeneity monotonically costs accuracy; dynamic rewiring is near-neutral;
hybrid inference improves over log-linear social updating; exact Bayesian
filtering (isolated) remains best calibrated. All results are properties of
this update rule and parameter regime, not claims about real populations.

<br>

---

<br>

## 1. Question

**Can a group of agents reach consensus without necessarily reaching the
truth — and can a lying minority manufacture that consensus?**

Sub-questions: How do coupling, adversary fraction, heterogeneity, dynamic
topology, and inference mode move consensus, accuracy, calibration, and
recovery after hidden-state changes?

<br>

---

<br>

## 2. Model

Hidden state $y_t\in\{1,\dots,K\}$ ($K=8$) transitions with probability
$q=0.01$ in experiments (live default 0.002) to a uniform other state. Agent
$i$ observes $y_t$ correctly with probability $1-\eta_i$; wrong observations
are uniform over the $K-1$ other states, exactly matching the likelihood.
Homogeneous mode: $\eta_i=\eta$ for all $i$, reproducing the v7.1 trajectory
exactly (verified). Heterogeneous mode draws seeded per-agent noise, trust,
stubbornness, and expertise profiles scaled by heterogeneity strength.

Default update (log-linear social aggregation, not exact Bayesian filtering):

$$\log \tilde b_i = (1-s_i)\left[\log b_i^t + w e_i \log P(o_i\mid s)\right] + s_i \log b_i^t$$

$$\log b_i^{t+1} \propto (1-\alpha_i)\log \tilde b_i + \alpha_i \frac{1}{|N(i)|}\sum_{j\in N(i)}\log b_j^t$$

with $\alpha_i=\mathrm{clip}(\alpha\cdot\mathrm{trust}_i)$, followed by
forgetting toward uniform. Hybrid mode prepends exact HMM transition
prediction. Exact-Bayes mode is isolated, homogeneous, adversary-free, static:
exact filtering conditional on prior, known parameters, and own observations.

Synthetic adversaries (fraction $f\le0.5$, at least one honest agent always
remains) replace their broadcast belief each step with a strength-weighted
belief concentrated on a false target (fixed offset, or rotating every 50
steps). This is a labelled simulation condition only.

Dynamic topology optionally rewires each existing edge with probability $p$
every $T$ steps, preserving edge count and symmetry, preventing
self-loops/duplicates. Connectivity is not guaranteed and is reported.

<br>

---

<br>

## 3. Metrics

Consensus = modal-decision share. Accuracy = share correct; honest accuracy
excludes adversaries; false-consensus share = share deciding the adversary
target. Calibration: Brier score, log loss, top-label ECE (10 equal-width
bins; individual-agent and population estimands separate), Murphy Brier
decomposition for binary agent-state forecasts. Recovery after transitions:
first-crossing and sustained (5 consecutive steps) time to accuracy ≥0.75,
with right-censoring counted and excluded from conditional means. Disagreement:
entropy, pairwise KL, Jensen–Shannon divergence, mutual information.

<br>

---

<br>

## 4. Experimental design

980 independent runs, 300 steps, 16 agents, calibration burn-in 50, tail final
50 steps.

Core: topology×noise factorial (20 seeds/cell). Phase: coupling
{0, 0.15, 0.35, 0.6, 0.9} × adversary fraction {0, 0.125, 0.25, 0.375} on
ring at noise 0.35 (20 seeds/cell). Heterogeneity {0, 0.4, 0.8} × dynamic
{off, on}. Inference: exact-Bayes isolated, log-linear isolated/ring, hybrid
ring. Adversary sensitivity: rotating target, weak strength, heterogeneous,
dynamic. The independent run is the replication unit; intervals are
deterministic 2000-resample run-level bootstrap CIs; paired effects use
same-seed differences. Full schema, seeds, timestamps, and versions are in
`results/benchmark_v8_runs.csv` and `results/experiment_config_v8.json`.

<br>

---

<br>

## 5. Results

<br>

### 5.1 False-consensus phase transition

<br>

<div align="center">
  <img src="figures/phase_transition.png" width="640" alt="Phase-transition heatmap of honest-agent accuracy across social coupling and synthetic adversary fraction">
  <br>
  <sub><em>Figure 1 — The false-consensus cliff: honest accuracy across coupling × adversary fraction.</em></sub>
</div>

<br>
<br>

<div align="center">
  <img src="figures/false_consensus.png" width="640" alt="Consensus, honest accuracy and false-consensus share as social coupling rises at 25 percent synthetic adversaries">
  <br>
  <sub><em>Figure 2 — At 25% adversaries, strong coupling manufactures consensus.</em></sub>
</div>

<br>

| Coupling | Adversaries | Consensus | Honest accuracy | False share | ECE | Sustained-recovery rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.15 | 0.25 | 0.738 | 0.958 | 0.255 | 0.217 | — |
| 0.35 | 0.25 | 0.719 | 0.925 | 0.276 | 0.213 | 0.884 |
| 0.60 | 0.25 | 0.613 | 0.754 | 0.399 | 0.277 | — |
| 0.90 | 0.125 | 0.787 | 0.237 | 0.721 | 0.556 | 0.142 |
| 0.90 | 0.25 | 0.965 | 0.017 | 0.948 | 0.884 | 0.020 |

Paired honest-accuracy effect at α=0.9, f=0.25 vs no adversaries: −0.784
(Cohen dz −3.19). At α≤0.35 adversaries mainly pollute population metrics
while honest agents stay accurate; strong coupling converts the false target
into an attractor. Note the consensus paradox: intermediate coupling shows
*lower* consensus (honest/adversary blocs split) before high coupling produces
near-total false consensus.

<br>

### 5.2 Inference comparison

<br>

<div align="center">
  <img src="figures/consensus_accuracy.png" width="640" alt="Consensus and accuracy by topology at noise 0.35">
  <br>
  <sub><em>Figure 3 — Agreement is not truth: consensus and accuracy by topology.</em></sub>
</div>

<br>

Exact-Bayes isolated: accuracy 0.9588, ECE 0.0198. Log-linear isolated
(no forgetting): 0.8488, ECE 0.1544 — transition prediction matters. Hybrid
ring: accuracy 0.9540, Brier 0.0709, sustained recovery 8.91 steps, beating
log-linear ring (0.9467, 0.0845, 9.56) on every headline metric while keeping
social exchange. Hybrid is not exact filtering once social aggregation and
forgetting apply; it is exact prediction plus approximate social update.

<br>

### 5.3 Heterogeneity and dynamic topology

<br>

<div align="center">
  <img src="figures/heterogeneity_dynamic.png" width="640" alt="Accuracy across heterogeneity strength for static and dynamic topology">
  <br>
  <sub><em>Figure 4 — Heterogeneity costs accuracy; dynamic rewiring is near-neutral.</em></sub>
</div>

<br>

Accuracy falls monotonically with heterogeneity (0.9467 → 0.9371 → 0.9246)
and ECE worsens (0.0298 → 0.0377). Dynamic rewiring changes accuracy by
≤0.001 in every heterogeneity cell: near-neutral here, neither healing nor
harming materially. Under adversaries (f=0.25), heterogeneity hurts more
(honest accuracy 0.838 vs 0.925 homogeneous), while dynamic topology remains
near-neutral (0.926). Rotating targets behave like fixed targets (honest
0.927); weak adversaries (strength 0.4) are far less damaging (honest 0.947,
false share 0.075).

<br>

### 5.4 Calibration

<br>

<div align="center">
  <img src="figures/calibration_reliability.png" width="640" alt="Individual-agent calibration reliability by topology at noise 0.35">
  <br>
  <sub><em>Figure 5 — Confidence, examined: individual-agent reliability at noise 0.35.</em></sub>
</div>

<br>

Core ring/noise-0.35 individual ECE is 0.0295–0.0298 across connected
topologies vs 0.0217 isolated: communication still worsens individual
calibration while raising consensus, replicating the v7.1 bounded finding at
16 agents. Adversaries destroy calibration in proportion to coupling
(ECE 0.884 in the false-consensus cell): the crowd is confident, agreed, and
wrong.

<br>

---

<br>

## 6. Discussion

The mechanism is double-counting plus amplification.

Log-linear aggregation
treats neighbour beliefs as fresh evidence; at high coupling the adversary's
repeated false broadcast is re-ingested through many paths until it dominates
local likelihoods. Weak coupling acts as a firewall: honest agents weight
their own observations enough that false share stays near the adversary share
itself. 
Practical reading, inside this model only: cap social weight, keep
independent evidence channels, and monitor honest/calibration metrics rather
than consensus alone. Consensus is the easiest metric to manufacture.

<br>

---

<br>

## 7. Limitations and red-team notes

- Synthetic adversaries are stylised (fixed/rotating false target, constant
  strength); real misinformation adapts, targets hubs, and exploits content.
- Log-linear aggregation double-counts shared evidence by construction; the
  phase transition is partly a property of this update rule.
- 16 agents, 8 states, 300 steps, one noise family; no real-world data.
- Recovery conditional means exclude censored events; rates must be read
  alongside (false-consensus cell sustained rate 0.02).
- Pooled reliability bins cluster agent-timesteps within runs; inference uses
  run-level ECE.
- Docker build/run and Render v8 deployment were verified live on
  2026-12-30 via `/health` version 8.

<br>

---

<br>

## 8. Reproducibility

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m experiments.benchmark --core-seeds 20 --phase-seeds 20 --robust-seeds 20 --steps 300
```

129 tests pass locally (84% coverage; agents/calibration/recovery 100%).
Homogeneous mode reproduces v7.1 trajectories exactly. Seeds, config,
timestamps, and software versions are recorded per run.

## References

- DeGroot, M. H. (1974). Reaching a consensus. *JASA* 69(345).
- Watts, D. J., & Strogatz, S. H. (1998). Collective dynamics of
  'small-world' networks. *Nature* 393.
- Brier, G. W. (1950). Verification of forecasts expressed in terms of
  probability. *Monthly Weather Review* 78(1).
- Murphy, A. H. (1973). A new vector partition of the probability score.
  *Journal of Applied Meteorology* 12(4).
- Jøsang, A., & Ismail, R. (2002). The beta reputation system. *Bled
  eConference* (trust weighting background).

*Curiosity, measured carefully — especially when agreement looks manufactured.*
