"""EmergenceLab v8 phase-transition + robustness experiments.

Design (controlled, no factorial explosion):
- core: topology x noise factorial (v7.1 reference design).
- phase: coupling x adversary-fraction sweep on ring at noise 0.35.
- heterogeneity x dynamic-topology factorial.
- inference comparison: exact_bayes (isolated) vs log_linear vs hybrid.
- adversary OFAT sensitivity (strategy/strength/heterogeneity/dynamic).
Independent simulation run is the replication unit; summaries are run-level
with deterministic percentile-bootstrap CIs (2000 resamples) and paired
same-seed effects where a reference condition exists.
"""
from __future__ import annotations
import argparse, csv, json, math, os, platform, statistics
from datetime import datetime, timezone
import numpy as np
from simulation.model import run_trial

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results")
METRICS = ["mean_tail_consensus", "mean_tail_accuracy", "mean_tail_honest_accuracy",
           "mean_tail_false_consensus_share", "mean_tail_brier_score", "mean_tail_log_loss",
           "mean_tail_js_divergence", "individual_ece", "population_ece",
           "mean_recovery_steps", "mean_sustained_recovery_steps",
           "recovery_rate", "sustained_recovery_rate"]
BASELINE = dict(num_agents=16, num_states=8, noise_level=0.35, coupling_alpha=0.35,
                forgetting_rate=0.01, topology="ring", communication=True,
                small_world_degree=4, small_world_rewiring=0.25,
                inference_mode="log_linear", state_change_probability=0.01,
                recovery_accuracy_threshold=0.75, recovery_sustained_window=5,
                agent_mode="homogeneous", heterogeneity_strength=0.0,
                adversary_fraction=0.0, adversary_strength=0.8,
                adversary_strategy="fixed_false", dynamic_topology=False,
                dynamic_rewire_interval=25, dynamic_rewire_probability=0.1)

def _finite(vals):
    return [float(v) for v in vals if isinstance(v, (int, float, np.floating)) and math.isfinite(float(v))]

def bootstrap_ci(vals, seed=20261230, resamples=2000):
    vals = np.array(_finite(vals), dtype=float)
    if len(vals) < 2:
        return (float(vals[0]), float(vals[0])) if len(vals) else (None, None)
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(resamples, len(vals)), replace=True).mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))

def summarize(vals):
    vals = _finite(vals); lo, hi = bootstrap_ci(vals)
    return {"n": len(vals), "mean": statistics.mean(vals) if vals else None,
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0 if vals else None,
            "median": statistics.median(vals) if vals else None,
            "ci95_low": lo, "ci95_high": hi}

def paired_effect(rows, condition, reference, metric):
    ref = {r["seed"]: r[metric] for r in rows if r["condition"] == reference}
    diffs = [r[metric] - ref[r["seed"]] for r in rows
             if r["condition"] == condition and r["seed"] in ref
             and math.isfinite(r[metric]) and math.isfinite(ref[r["seed"]])]
    if not diffs:
        return {}
    lo, hi = bootstrap_ci(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0
    return {"paired_n": len(diffs), "mean_difference": statistics.mean(diffs),
            "ci95_low": lo, "ci95_high": hi,
            "cohen_dz": statistics.mean(diffs) / sd if sd else None}

def conditions(core_seeds=20, phase_seeds=20, robust_seeds=20):
    out = []
    for noise in (0.15, 0.35, 0.55):
        for topo in ("isolated", "ring", "star", "small_world", "complete"):
            cfg = dict(BASELINE, noise_level=noise, topology=topo, communication=topo != "isolated")
            out.append((f"core_{topo}_noise{noise}", "core", core_seeds, cfg))
    for coupling in (0.0, 0.15, 0.35, 0.6, 0.9):
        for adv in (0.0, 0.125, 0.25, 0.375):
            cfg = dict(BASELINE, coupling_alpha=coupling, adversary_fraction=adv)
            out.append((f"phase_coupling{coupling}_adv{adv}", "phase", phase_seeds, cfg))
    for het in (0.0, 0.4, 0.8):
        for dyn in (False, True):
            cfg = dict(BASELINE, agent_mode="heterogeneous" if het else "homogeneous",
                       heterogeneity_strength=het, dynamic_topology=dyn)
            out.append((f"het{het}_dynamic{int(dyn)}", "heterogeneity_dynamic", robust_seeds, cfg))
    out.append(("infer_exact_bayes_isolated", "inference", robust_seeds,
                dict(BASELINE, topology="isolated", communication=False,
                     inference_mode="exact_bayes", forgetting_rate=0.0)))
    out.append(("infer_loglinear_isolated", "inference", robust_seeds,
                dict(BASELINE, topology="isolated", communication=False, forgetting_rate=0.0)))
    out.append(("infer_loglinear_ring", "inference", robust_seeds, dict(BASELINE)))
    out.append(("infer_hybrid_ring", "inference", robust_seeds,
                dict(BASELINE, inference_mode="hybrid")))
    out.append(("adv_rotating_frac0.25", "adversary", robust_seeds,
                dict(BASELINE, adversary_fraction=0.25, adversary_strategy="rotating_false")))
    out.append(("adv_weak_frac0.25_strength0.4", "adversary", robust_seeds,
                dict(BASELINE, adversary_fraction=0.25, adversary_strength=0.4)))
    out.append(("adv_heterogeneous_frac0.25", "adversary", robust_seeds,
                dict(BASELINE, adversary_fraction=0.25, agent_mode="heterogeneous",
                     heterogeneity_strength=0.8)))
    out.append(("adv_dynamic_frac0.25", "adversary", robust_seeds,
                dict(BASELINE, adversary_fraction=0.25, dynamic_topology=True)))
    return out

def run_all(core_seeds=20, phase_seeds=20, robust_seeds=20, steps=300):
    timestamp = datetime.now(timezone.utc).isoformat()
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "platform": platform.platform()}
    rows, reliability = [], []
    for name, study, nseeds, cfg in conditions(core_seeds, phase_seeds, robust_seeds):
        for seed in range(nseeds):
            result = run_trial(steps=steps, seed=seed, **cfg)
            bins = result.pop("_reliability_bins")
            pop_bins = result.pop("_population_reliability_bins")
            rows.append({"model_version": "8", "study": study, "condition": name,
                         "seed": seed, "steps": steps,
                         "execution_timestamp_utc": timestamp,
                         "python_version": versions["python"],
                         "numpy_version": versions["numpy"],
                         "platform": versions["platform"], **cfg, **result})
            if study == "core":
                for scope, bb in (("individual_agent", bins), ("population_mean_belief", pop_bins)):
                    for b in bb:
                        reliability.append({"model_version": "8", "condition": name,
                                            "topology": cfg["topology"],
                                            "noise_level": cfg["noise_level"],
                                            "seed": seed, "scope": scope, **b})
        print(name, "done", flush=True)
    meta = {"timestamp": timestamp, "versions": versions, "core_seeds": core_seeds,
            "phase_seeds": phase_seeds, "robust_seeds": robust_seeds, "steps": steps,
            "design": "core topology x noise; phase coupling x adversary; heterogeneity x dynamic; inference exact/loglinear/hybrid; adversary OFAT; run=replicate; bootstrap 2000 run-level; calibration burn-in 50; tail final 50",
            "baseline": BASELINE}
    return rows, reliability, meta

def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def summary_rows(rows):
    out = []
    for condition in sorted(set(r["condition"] for r in rows)):
        group = [r for r in rows if r["condition"] == condition]; first = group[0]
        row = {"model_version": "8", "study": first["study"], "condition": condition,
               "topology": first["topology"], "noise_level": first["noise_level"],
               "num_agents": first["num_agents"], "coupling_alpha": first["coupling_alpha"],
               "agent_mode": first["agent_mode"],
               "heterogeneity_strength": first["heterogeneity_strength"],
               "adversary_fraction": first["adversary_fraction"],
               "adversary_strength": first["adversary_strength"],
               "adversary_strategy": first["adversary_strategy"],
               "dynamic_topology": first["dynamic_topology"],
               "inference_mode": first["inference_mode"],
               "independent_runs": len(group)}
        for m in METRICS:
            for k, v in summarize([r[m] for r in group]).items():
                row[f"{m}_{k}"] = v
        reference = None
        if first["study"] == "core" and first["topology"] != "isolated":
            reference = f"core_isolated_noise{first['noise_level']}"
        elif first["study"] == "phase" and first["adversary_fraction"] > 0:
            reference = f"phase_coupling{first['coupling_alpha']}_adv0.0"
        if reference:
            for m in ("mean_tail_consensus", "mean_tail_accuracy",
                      "mean_tail_honest_accuracy", "individual_ece",
                      "mean_sustained_recovery_steps"):
                for k, v in paired_effect(rows, condition, reference, m).items():
                    row[f"paired_vs_reference_{m}_{k}"] = v
        out.append(row)
    return out

def reliability_summary(rows):
    out = []
    keys = sorted(set((r["topology"], r["noise_level"], r["scope"], r["bin"]) for r in rows))
    for topo, noise, scope, b in keys:
        g = [r for r in rows if (r["topology"], r["noise_level"], r["scope"], r["bin"]) == (topo, noise, scope, b)]
        count = sum(r["count"] for r in g)
        mf = sum(r["count"] * r["mean_forecast"] for r in g if r["count"]) / count if count else None
        of = sum(r["count"] * r["observed_frequency"] for r in g if r["count"]) / count if count else None
        out.append({"model_version": "8", "topology": topo, "noise_level": noise,
                    "scope": scope, "bin": b, "lower": g[0]["lower"], "upper": g[0]["upper"],
                    "pooled_count": count, "pooled_mean_forecast": mf,
                    "pooled_observed_frequency": of,
                    "pooled_gap": of - mf if count else None,
                    "note": "pooled agent-timesteps clustered within runs; inferential ECE CIs are run-level in summary"})
    return out

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-seeds", type=int, default=20)
    ap.add_argument("--phase-seeds", type=int, default=20)
    ap.add_argument("--robust-seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--output-dir", default=RESULTS)
    a = ap.parse_args(argv)
    rows, rel, meta = run_all(a.core_seeds, a.phase_seeds, a.robust_seeds, a.steps)
    write_csv(os.path.join(a.output_dir, "benchmark_v8_runs.csv"), rows)
    write_csv(os.path.join(a.output_dir, "benchmark_v8_summary.csv"), summary_rows(rows))
    write_csv(os.path.join(a.output_dir, "reliability_v8.csv"), reliability_summary(rel))
    with open(os.path.join(a.output_dir, "experiment_config_v8.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {len(rows)} run rows to {a.output_dir}")
    return rows

if __name__ == "__main__":
    main()
