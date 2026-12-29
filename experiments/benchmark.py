"""Reproducible ablation: communication/topology/noise across seeds."""
import csv, itertools, os, statistics
from simulation.model import run_trial

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "benchmark.csv")

def main(seeds=range(20), steps=300):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    conditions = [
        ("isolated", dict(communication=False, topology="isolated")),
        ("ring", dict(communication=True, topology="ring")),
        ("star", dict(communication=True, topology="star")),
        ("complete", dict(communication=True, topology="complete")),
    ]
    for noise in (0.15, 0.35, 0.55):
        for name, kwargs in conditions:
            trials = [run_trial(steps=steps, seed=s, noise_level=noise, **kwargs) for s in seeds]
            row = {"noise": noise, "condition": name, "seeds": len(trials)}
            for key in trials[0]:
                vals = [t[key] for t in trials]
                row[key] = statistics.mean(vals)
                row[key + "_std"] = statistics.pstdev(vals)
            rows.append(row)
            print(row)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {OUT}")

if __name__ == "__main__":
    main()
