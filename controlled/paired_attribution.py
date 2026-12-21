"""Targeted learned-model attribution test with paired passive laws.

Both worlds in a pair share their learned model and passive record. All pairs
are retained, and independent active evidence observes the missing action.
"""

from pathlib import Path

import numpy as np
from run import LEVELS, savecsv

ROOT = Path(__file__).resolve().parent


def train_policy(prob, steps=32):
    theta = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-theta))
        theta += 2 * p * (1 - p) * (prob[1] - prob[0])
    return 1 / (1 + np.exp(-theta))


rows = []
data = []
for pair in range(400):
    rng = np.random.default_rng(661719 + pair)
    p0 = rng.uniform(0.5, 0.7)
    gap = rng.uniform(0.12, 0.24)
    observed = rng.binomial(128, p0)
    learned0 = (observed + 0.5) / 129
    learned1 = 0.5 / 2.5
    assert learned0 > learned1
    # Both paired worlds have exactly the same learned model and deployed policy.
    passive = rng.binomial(64, p0) / 64
    for kind in [0, 1]:
        p1 = p0 + gap if kind else p0 - gap
        effect = max(0, p1 - p0)
        learnedpi = train_policy([learned0, learned1])
        oraclepi = train_policy([p0, p1])
        teacher_effect = (oraclepi - learnedpi) * (p1 - p0)
        counts = 0
        prev = 0
        for n in LEVELS:
            counts += rng.binomial(n - prev, p1)
            prev = n
            fitted1 = (counts + 0.5) / (n + 2.5)
            estimate = max(0, fitted1 - learned0)
            decision = int(fitted1 > learned0)
            rows.append(
                dict(
                    pair=pair,
                    kind=kind,
                    n=n,
                    p0=p0,
                    p1=p1,
                    gap=gap,
                    passive=passive,
                    learned0=learned0,
                    learned1=learned1,
                    model_effect=effect,
                    estimated_effect=estimate,
                    error=abs(effect - estimate),
                    predicted_class=decision,
                    correct=int(decision == kind),
                    successes=int(counts),
                    passive_successes=int(observed),
                    teacher_effect=teacher_effect,
                    learned_policy=learnedpi,
                    oracle_policy=oraclepi,
                )
            )
savecsv(ROOT / "results" / "paired_attribution.csv", rows)
print("paired worlds", 800, "records", len(rows), flush=True)
