import math
from statistics import NormalDist
def decide(method,S,u,q_alpha=0.,xi=0.,tau_u=0.,verification_budget=0):
    q_eff = max(0., q_alpha)
    B = max(0., u + q_eff)
    L = S - B - xi
    if method in ("react_wm","codex_cli_wm","positive_gain"):
        accept=S>0; decision="Simulated" if accept else "Fallback"
    elif method=="uncertainty_threshold":
        accept=S>0 and u<=tau_u; decision="Simulated" if accept else "Fallback"
    elif method=="wait":
        accept=L>0
        decision="Simulated" if accept else ("Verify" if S-xi>0 and verification_budget>0 else "Fallback")
    else: raise ValueError(method)
    return {"B":B if method=="wait" else None,"xi":xi if method=="wait" else None,
            "L":L if method=="wait" else None,"decision":decision,"accepted":accept}
def sampling_boundary(horizon,n_sim,delta,variance_scale,paired_gains=None):
    """Empirical normal radius for a mean paired gain, already horizon-aggregated.

    No horizon multiplier: gains already contain the horizon's return. Never
    cap a large empirical uncertainty merely to force the acceptance gate open.
    Legacy callers use independently fitted rollout spread as a fallback.
    """
    if not (0<delta<1 and n_sim>0 and math.isfinite(variance_scale) and variance_scale>=0):
        raise ValueError("Invalid calibrated sampling configuration")
    spread=variance_scale
    if paired_gains is not None:
        gains=[float(x) for x in paired_gains]
        if len(gains)!=n_sim or any(not math.isfinite(x) or not -1<=x<=1 for x in gains):
            raise ValueError("Invalid paired rollout gains")
        if n_sim>1:
            mean=sum(gains)/n_sim
            spread=math.sqrt(sum((x-mean)**2 for x in gains)/(n_sim-1))
    return max(.02,NormalDist().inv_cdf(1-delta)*spread/math.sqrt(n_sim))
