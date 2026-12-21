"""Independent reconstruction checks from saved acquisition records and models."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from run import LEVELS, evaluate, fit, optimal, softmax, world

ROOT = Path(__file__).resolve().parent
out = ROOT / "results"
errors = []
with (out / "requests.csv").open() as f:
    rows = list(csv.DictReader(f))
lookup = {
    (int(float(x["world"])), int(float(x["n"])), x["mode"], float(x["scale"])): x
    for x in rows
}
checked = 0
for path in sorted((ROOT / "checkpoints").glob("world_*.npz")):
    z = np.load(path)
    wid = int(path.stem.split("_")[-1])
    P = z["P"]
    r = z["r"]
    rho = z["rho"]
    H = int(z["H"])
    base = z["base"]
    if wid < 1000:
        continue
    assert np.all(z["counts"] >= 0) and np.all(z["counts"][:, P == 0] == 0)
    assert np.all(np.diff(z["counts"], axis=0) >= 0)
    for idx in [0, 7, 15]:
        Ph = fit(z["counts"][idx], P > 0)
        n = LEVELS[idx]
        j = evaluate(P, r, base, H, rho)[0]
        jh, gh, _, _ = evaluate(Ph, r, base, H, rho, True)
        for mode in ["planning", "teaching"]:
            candidate = (
                optimal(Ph, r, H)
                if mode == "planning"
                else softmax(np.log(base) + H * gh / (np.linalg.norm(gh) + 1e-12))
            )
            true = evaluate(P, r, candidate, H, rho)[0] - j
            pred = evaluate(Ph, r, candidate, H, rho)[0] - jh
            row = lookup[(wid, n, mode, 1.0)]
            errors.extend(
                [abs(true - float(row["true"])), abs(pred - float(row["pred"]))]
            )
            checked += 1
with (out / "online.csv").open() as f:
    online = list(csv.DictReader(f))
olook = {(int(x["world"]), x["method"], int(x["cycle"])): x for x in online}
for path in sorted((ROOT / "checkpoints").glob("online_*.npz")):
    parts = path.stem.split("_")
    wid = int(parts[1])
    method = " ".join(parts[2:])
    z = np.load(path)
    for k in [0, 20, 40, 60, 80]:
        j = evaluate(z["P"], z["r"], softmax(z["theta"][k]), int(z["H"]), z["rho"])[0]
        row = olook[(wid, method, k)]
        errors.append(abs(j - float(row["return_value"])))
        assert int(z["counts"][k].sum()) == int(row["queries"])
neural_error = []
for path in sorted((ROOT / "checkpoints").glob("neural_*.npz")):
    z = np.load(path)
    X = np.concatenate(
        [np.repeat(np.eye(16), 4, axis=0), np.tile(np.eye(4), (16, 1))], axis=1
    )
    logits = np.matmul(np.tanh(np.matmul(X, z["w1"]) + z["b1"]), z["w2"]) + z["b2"]
    supports = np.array([world(int(w))[0] > 0 for w in z["worlds"]]).reshape(-1, 64, 16)
    logits = np.where(supports, logits, -1e9)
    probs = softmax(logits).reshape(-1, 16, 4, 16)
    neural_error.append(float(np.max(abs(probs - z["models"]))))
    assert np.allclose(probs, z["models"], atol=3e-6)
assert max(errors) < 1e-9
with (out / "paired_attribution.csv").open() as f:
    paired = list(csv.DictReader(f))
for pair in range(400):
    x = [r for r in paired if int(r["pair"]) == pair]
    assert len({r["passive"] for r in x}) == 1
    assert len({r["learned0"] for r in x}) == 1
    assert len({r["learned1"] for r in x}) == 1
result = {
    "reconstructed_requests": checked,
    "max_return_reconstruction_error": max(errors),
    "neural_batches": len(neural_error),
    "max_neural_reconstruction_error": max(neural_error),
    "paired_passive_checks": 400,
    "status": "PASS",
}
(out / "validation.json").write_text(json.dumps(result, indent=2))
print(result)
hashes = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in ROOT.rglob("*")
    if p.is_file() and p.suffix in [".csv", ".npz", ".py", ".md"]
}
(out / "SHA256.json").write_text(json.dumps(hashes, indent=2))
