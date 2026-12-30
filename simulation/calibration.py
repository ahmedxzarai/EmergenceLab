"""Calibration metrics with explicit binning and scope.

Top-label calibration: forecast = max belief, outcome = argmax decision is
the true state. Individual-agent calibration pools agent forecasts;
population calibration uses one mean-belief forecast per timestep. They are
different estimands and are never interchanged.

Brier decomposition uses Murphy's reliability-resolution-uncertainty form for
binary forecasts. Here every agent-state probability is one binary forecast
(event: that state is true), grouped into the same equal-width bins. The
decomposition is exact for bin-mean forecasts; raw binary Brier is also
reported. Multiclass Brier in the model equals K * raw binary Brier.
"""
from __future__ import annotations
import math
import numpy as np

def _validate(probabilities, outcomes, n_bins):
    p=np.asarray(probabilities,dtype=float).ravel(); y=np.asarray(outcomes,dtype=float).ravel()
    if p.shape!=y.shape: raise ValueError("probabilities and outcomes must have same shape")
    if not isinstance(n_bins,(int,np.integer)) or isinstance(n_bins,bool) or not 1<=n_bins<=100: raise ValueError("n_bins must be an integer in [1,100]")
    if len(p) and (not np.all(np.isfinite(p)) or np.any((p<0)|(p>1))): raise ValueError("probabilities must be finite and in [0,1]")
    if len(y) and (not np.all(np.isfinite(y)) or np.any((y!=0)&(y!=1))): raise ValueError("outcomes must be binary")
    return p,y,int(n_bins)

def reliability_bins(probabilities,outcomes,n_bins=10):
    """Equal-width bins [0,1/n), ..., [(n-1)/n,1]; empty bins retained."""
    p,y,n_bins=_validate(probabilities,outcomes,n_bins); rows=[]
    # min() puts p=1 in final bin; all other edges are left-closed.
    idx=np.minimum((p*n_bins).astype(int),n_bins-1) if len(p) else np.array([],dtype=int)
    for b in range(n_bins):
        m=idx==b; count=int(m.sum())
        rows.append({"bin":b,"lower":b/n_bins,"upper":(b+1)/n_bins,"count":count,
            "mean_forecast":float(p[m].mean()) if count else None,
            "observed_frequency":float(y[m].mean()) if count else None,
            "gap":float(y[m].mean()-p[m].mean()) if count else None})
    return rows

def expected_calibration_error(probabilities,outcomes,n_bins=10):
    p,y,n_bins=_validate(probabilities,outcomes,n_bins)
    if len(p)==0: return None
    return float(sum((r["count"]/len(p))*abs(r["gap"]) for r in reliability_bins(p,y,n_bins) if r["count"]))

def brier_decomposition(probabilities,outcomes,n_bins=10):
    p,y,n_bins=_validate(probabilities,outcomes,n_bins)
    if len(p)==0: return {"count":0,"raw_brier":None,"binned_brier":None,"reliability":None,"resolution":None,"uncertainty":None,"base_rate":None,"n_bins":n_bins}
    rows=reliability_bins(p,y,n_bins); base=float(y.mean()); rel=res=0.0; binned=np.empty_like(p)
    idx=np.minimum((p*n_bins).astype(int),n_bins-1)
    for r in rows:
        if not r["count"]: continue
        w=r["count"]/len(p); rel+=w*(r["mean_forecast"]-r["observed_frequency"])**2
        res+=w*(r["observed_frequency"]-base)**2; binned[idx==r["bin"]]=r["mean_forecast"]
    unc=base*(1-base)
    return {"count":len(p),"raw_brier":float(np.mean((p-y)**2)),"binned_brier":float(np.mean((binned-y)**2)),
            "reliability":float(rel),"resolution":float(res),"uncertainty":float(unc),"base_rate":base,"n_bins":n_bins}

def calibration_summary(probabilities,outcomes,n_bins=10):
    p,y,n_bins=_validate(probabilities,outcomes,n_bins)
    return {"count":len(p),"n_bins":n_bins,"binning":"equal_width_[lower,upper)_final_bin_includes_1",
            "ece":expected_calibration_error(p,y,n_bins),"mean_forecast":float(p.mean()) if len(p) else None,
            "observed_frequency":float(y.mean()) if len(y) else None,"reliability_bins":reliability_bins(p,y,n_bins)}
