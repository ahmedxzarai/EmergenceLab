# EmergenceLab v6

**Decentralized belief emergence under noisy local observations.**

Live dashboard: https://emergencelab.onrender.com

EmergenceLab studies a precise question:

> Can agents reach accurate consensus about a hidden state when each agent sees only noisy local evidence and communicates only with graph neighbours?

## What is real in v6

- A hidden categorical state evolves over time.
- Every agent maintains a probability distribution (belief) over states.
- Every agent receives an independent noisy observation.
- Agents exchange beliefs only through a configurable graph topology: isolated, ring, star, or complete.
- Beliefs update with a log-linear Bayesian/social rule and a forgetting rate, preventing irreversible lock-in after state changes.
- Entropy, pairwise KL divergence, mutual information, accuracy, consensus, and connectivity are **computed from the actual beliefs and graph**. Dashboard metrics are not independently sampled.
- Seeds make trials reproducible.
- A benchmark compares communication conditions across noise levels and seeds.

This is not a neural-network project and does not claim PyTorch training. It is an information-theoretic multi-agent simulation.

## Model

For agent \(i\), observation \(o_i\), neighbour set \(N(i)\):

\[
\log b_i^{t+1} \propto (1-\alpha)\left[\log b_i^t + w\log P(o_i\mid s)\right]
+ \alpha \frac{1}{|N(i)|}\sum_{j\in N(i)}\log b_j^t
\]

followed by normalization and forgetting toward the uniform distribution.

## Run locally

```bash
pip install -r requirements.txt
python run.py
```

Open http://localhost:5000

Environment variables: `NUM_AGENTS`, `NUM_STATES`, `NOISE_LEVEL`, `COUPLING_ALPHA`, `TOPOLOGY`, `SEED`, `PORT`.

## Tests and benchmark

```bash
pip install -r requirements-dev.txt
pytest -q
python -m experiments.benchmark
```

Benchmark output: `results/benchmark.csv` (20 seeds × 3 noise levels × 4 communication conditions).

Representative result from the included benchmark: at noise 0.55, communication raises tail consensus from about 0.988 (isolated) to about 0.996–0.997 (connected topologies), while reducing mean pairwise KL from about 0.112 to about 0.014–0.017. Accuracy remains about 0.976–0.979, showing consensus and truth are related but not identical.

## Deployment

Render runs the Docker image from `render.yaml`. The web service serves the Flask-SocketIO dashboard; a separate process advances the simulation and atomically publishes `results/live_dashboard.json`.

Render free services may sleep after inactivity. An external cron ping can reduce cold-start delay for portfolio demos; it is not part of the scientific model.

## Structure

- `simulation/model.py` — decentralized belief model and metrics
- `simulation/trainer.py` — live simulation publisher
- `visualization/` — Flask-SocketIO dashboard
- `experiments/benchmark.py` — reproducible ablation
- `tests/test_model.py` — probability, reproducibility, metric, and communication tests
- `paper/` — research notes and figures

## Author

Ahmed Zarai

## License

MIT — see `LICENSE.txt`.
