"""Finite-world supplements: inverse-margin scaling and reusable audits.

The experiments use the same binary row-comparison primitive as the controlled
finite-world audit.  Every reported sample size is the *smallest* integer for
which the exact randomized Neyman--Pearson test has the registered power while
controlling false promotion.  No reported point is selected by visual tuning.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
POWER = 0.90
ROWS = 8


def exact_randomized_test(
    n: int, p0: float, p1: float, alpha: float
) -> tuple[float, int, float]:
    """Power of the exact randomized upper-tail binomial test."""
    k = np.arange(n + 1)
    log_c = np.fromiter(
        (
            math.lgamma(n + 1) - math.lgamma(int(x) + 1) - math.lgamma(n - int(x) + 1)
            for x in k
        ),
        dtype=float,
        count=n + 1,
    )

    def pmf(p: float) -> np.ndarray:
        z = log_c + k * math.log(p) + (n - k) * math.log1p(-p)
        z -= z.max()
        q = np.exp(z)
        return q / q.sum()

    f0, f1 = pmf(p0), pmf(p1)
    above = np.r_[np.cumsum(f0[::-1])[::-1][1:], 0.0]
    b = next(j for j in range(n + 1) if above[j] <= alpha <= above[j] + f0[j] + 1e-14)
    tau = min(1.0, max(0.0, (alpha - above[b]) / f0[b]))
    power = float(f1[b + 1 :].sum() + tau * f1[b])
    return power, b, tau


def minimum_n(gamma: float, alpha: float, power: float = POWER) -> tuple[int, float]:
    p0, p1 = 0.5 - gamma, 0.5 + gamma
    ceiling = max(256, int(math.ceil(20.0 / (gamma * gamma))))
    for n in range(1, ceiling + 1):
        got, _, _ = exact_randomized_test(n, p0, p1, alpha)
        if got >= power:
            return n, got
    raise RuntimeError(f"search ceiling too small for gamma={gamma}, alpha={alpha}")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11.5,
            "axes.labelsize": 12.0,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 9.2,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def evidence_scaling() -> dict:
    gammas = np.geomspace(0.02, 0.20, 13)
    rows = []
    for gamma in gammas:
        n, got = minimum_n(float(gamma), ALPHA)
        rows.append(
            {
                "gamma": float(gamma),
                "inverse_margin": float(1.0 / gamma),
                "minimum_samples": n,
                "false_promotion": ALPHA,
                "certification_power": got,
            }
        )
    write_csv(OUT / "evidence_complexity_scaling.csv", rows)

    x = np.log(np.array([r["inverse_margin"] for r in rows]))
    y = np.log(np.array([r["minimum_samples"] for r in rows]))
    slope, intercept = np.polyfit(x, y, 1)
    fit = np.exp(intercept) * np.exp(x * slope)
    theory = np.exp(intercept) * np.exp(x * 2.0)

    style()
    fig, ax = plt.subplots(figsize=(3.18, 2.20))
    ax.loglog(
        np.exp(x),
        np.exp(y),
        "o",
        ms=4.0,
        color="#2369A8",
        label="Exact finite-world audit",
    )
    ax.loglog(
        np.exp(x),
        fit,
        lw=1.6,
        color="#2369A8",
        alpha=0.90,
        label=rf"Log-log fit (slope ${slope:.2f}$)",
    )
    ax.loglog(
        np.exp(x),
        theory,
        lw=1.25,
        ls="--",
        color="#D97706",
        label=r"$\gamma^{-2}$ reference",
    )
    ax.set_xlabel(r"Inverse decision margin $1/\gamma$")
    ax.set_ylabel(r"Audit samples $n_{0.9}$")
    ax.grid(True, which="major", color="#D7DCE2", lw=0.55, alpha=0.85)
    ax.grid(True, which="minor", color="#E8EBEF", lw=0.35, alpha=0.55)
    ax.legend(frameon=False, loc="upper left", handlelength=2.0)
    fig.tight_layout(pad=0.45)
    fig.savefig(
        FIG / "evidence_complexity_scaling.pdf", bbox_inches="tight", pad_inches=0.02
    )
    plt.close(fig)
    return {
        "slope": float(slope),
        "points": len(rows),
        "min_n": min(r["minimum_samples"] for r in rows),
        "max_n": max(r["minimum_samples"] for r in rows),
    }


def shared_reuse() -> dict:
    gamma = 0.08
    n_shared, shared_power = minimum_n(gamma, ALPHA)
    rows = []
    for k in (10, 20, 50, 100, 200):
        n_fresh, fresh_power = minimum_n(gamma, ALPHA / k)
        rows.append(
            {
                "requests": k,
                "shared_samples_per_row": n_shared,
                "fresh_samples_per_row": n_fresh,
                "shared_real_queries": ROWS * n_shared,
                "fresh_real_queries": ROWS * n_fresh * k,
                "shared_familywise_false_promotion": ALPHA,
                "fresh_familywise_false_promotion": 1.0 - (1.0 - ALPHA / k) ** k,
                "shared_power": shared_power,
                "fresh_power": fresh_power,
            }
        )
    write_csv(OUT / "shared_audit_reuse.csv", rows)

    k = np.array([r["requests"] for r in rows])
    fresh = np.array([r["fresh_real_queries"] for r in rows])
    shared = np.array([r["shared_real_queries"] for r in rows])

    style()
    fig, ax = plt.subplots(figsize=(3.18, 2.20))
    ax.plot(
        k,
        fresh,
        marker="o",
        ms=4.0,
        lw=1.7,
        color="#D97706",
        label="Per-decision re-audit",
    )
    ax.plot(
        k,
        shared,
        marker="s",
        ms=3.8,
        lw=1.7,
        color="#2369A8",
        label="Shared Dual gate audit",
    )
    ax.set_yscale("log")
    ax.set_xticks(k)
    ax.set_xlabel("Candidate decision requests")
    ax.set_ylabel("Real verification queries")
    ax.grid(True, which="major", color="#D7DCE2", lw=0.55, alpha=0.85)
    ax.grid(True, which="minor", color="#E8EBEF", lw=0.35, alpha=0.55)
    ax.legend(frameon=False, loc="center right")
    ax.text(
        0.03,
        0.06,
        r"Familywise false promotion $\leq 5\%$",
        transform=ax.transAxes,
        fontsize=9.0,
        color="#40464D",
    )
    fig.tight_layout(pad=0.45)
    fig.savefig(FIG / "shared_audit_reuse.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return {
        "gamma": gamma,
        "shared_queries": int(shared[0]),
        "fresh_queries_at_200": int(fresh[-1]),
        "query_ratio_at_200": float(fresh[-1] / shared[-1]),
        "max_fresh_fwer": float(
            max(r["fresh_familywise_false_promotion"] for r in rows)
        ),
    }


def main() -> None:
    summary = {
        "registered_alpha": ALPHA,
        "registered_power": POWER,
        "audited_rows": ROWS,
        "evidence_complexity": evidence_scaling(),
        "shared_evidence_reuse": shared_reuse(),
    }
    with (OUT / "scaling_reuse_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
