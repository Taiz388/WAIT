"""Learned finite world models; all simulator access is explicit and counted."""

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LEVELS = [1, 2, 3, 5, 8, 12, 20, 32, 50, 80, 128, 200, 320, 512, 1024, 2048]
S, A = 16, 4


def savecsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def softmax(x):
    z = np.exp(x - x.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def world(wid):
    rng = np.random.default_rng(39117 + wid * 101)
    family = wid % 3
    H = [4, 8, 12][(wid // 3) % 3]
    P = np.zeros((S, A, S))
    for s in range(S):
        for a in range(A):
            if family == 0:
                dest = rng.choice(S, 3, replace=False)
            elif family == 1:
                dest = np.unique([min(S - 1, s + 1 + (a % 2)), max(0, s - 1), s])
            else:
                i, j = divmod(s, 4)
                di, dj = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]
                dest = np.unique(
                    [
                        s,
                        4 * min(3, max(0, i + di)) + min(3, max(0, j + dj)),
                        rng.integers(S),
                    ]
                )
            P[s, a, dest] = rng.dirichlet(np.full(len(dest), 0.45))
    if family == 0:
        reward = rng.uniform(0, 1, S)
    elif family == 1:
        reward = np.linspace(0, 1, S) ** 3
    else:
        reward = np.zeros(S)
        reward[-1] = 1.0
        reward[rng.integers(1, S - 1)] = 0.3
    r = np.repeat(reward[:, None], A, axis=1) / H
    rho = np.zeros(S)
    rho[0] = 1.0
    return P, r, rho, H, ["sparse", "chain", "grid"][family]


def acquire(P, n, rng, counts=None):
    """Actual categorical row observations stored as sufficient statistics."""
    if counts is None:
        counts = np.zeros_like(P, dtype=np.int64)
    target = np.full((S, A), n, dtype=int)
    target.ravel()[::5] = max(1, n // 8)
    for s in range(S):
        for a in range(A):
            k = int(target[s, a] - counts[s, a].sum())
            if k > 0:
                counts[s, a] += rng.multinomial(k, P[s, a])
    return counts


def fit(counts, support):
    x = counts + 0.5 * support
    return x / x.sum(-1, keepdims=True)


def evaluate(P, r, pi, H, rho, grad=False):
    pp = np.broadcast_to(pi, (H, S, A))
    V = np.zeros((H + 1, S))
    Q = np.zeros((H, S, A))
    for t in range(H - 1, -1, -1):
        Q[t] = r + np.einsum("sak,k->sa", P, V[t + 1])
        V[t] = (pp[t] * Q[t]).sum(-1)
    mu = np.zeros((H, S, A))
    d = rho.copy()
    g = np.zeros((S, A))
    for t in range(H):
        mu[t] = d[:, None] * pp[t]
        if grad:
            g += mu[t] * (Q[t] - V[t, :, None])
        d = np.einsum("sa,sak->k", mu[t], P)
    return float(rho @ V[0]), g, V, mu


def optimal(P, r, H):
    v = np.zeros(S)
    pi = np.zeros((H, S, A))
    for t in range(H - 1, -1, -1):
        q = r + np.einsum("sak,k->sa", P, v)
        a = q.argmax(-1)
        pi[t, np.arange(S), a] = 1.0
        v = q[np.arange(S), a]
    return pi


def stationary(P, r, H, rho):
    p = optimal(P, r, H).mean(0)
    return 0.8 * p + 0.2 / A


def exact_radius(P, Ph, pi, r, H, rho):
    j, g, v, mu = evaluate(P, r, pi, H, rho, True)
    jh, gh, vh, muh = evaluate(Ph, r, pi, H, rho, True)
    tv = np.abs(P - Ph).sum(-1) / 2
    d = (mu * tv).sum((1, 2))
    D = np.minimum(1, np.r_[0, np.cumsum(d[:-1])])
    bv = sum(np.ptp(vh[t + 1]) * d[t] for t in range(H))
    bg = 2 * np.sqrt(2) / H * np.sum((np.arange(H) + 1) * D)
    return j, jh, g, gh, bv, bg, float(np.mean(tv)), v, vh, mu


def feasible_radius(counts, Ph, support, pi, r, H, rho, alpha=0.05):
    # Hoeffding for every supported coordinate, unioned across all rows.
    n = counts.sum(-1)
    empirical = counts / np.maximum(1, n[..., None])
    rad = np.sqrt(np.log(2 * int(support.sum()) / alpha) / (2 * np.maximum(1, n)))
    tv = np.minimum(
        1, 0.5 * np.abs(empirical - Ph).sum(-1) + 0.5 * support.sum(-1) * rad
    )
    _, _, v, mu = evaluate(Ph, r, pi, H, rho)
    # Uniform row bound is valid under any selected true occupancy.
    b = sum(np.ptp(v[t + 1]) * tv.max() for t in range(H))
    return b


def uncertainty(counts, H, pi, P, r, rho):
    _, _, v, mu = evaluate(P, r, pi, H, rho)
    n = counts.sum(-1)
    return (
        float(sum(np.ptp(v[t + 1]) * (mu[t] / np.sqrt(n + 1)).sum() for t in range(H)))
        + 1e-8
    )


def one_world(wid):
    P, r, rho, H, fam = world(wid)
    support = P > 0
    rng = np.random.default_rng(80891 + wid * 11)
    reference_counts = acquire(P, 32, rng)
    Pr = fit(reference_counts, support)
    base = stationary(Pr, r, H, rho)
    theta = np.log(base)
    j0 = evaluate(P, r, base, H, rho)[0]
    candidates = [base] + [softmax(rng.normal(0, 2, (S, A))) for _ in range(7)]
    values = np.array([evaluate(P, r, p, H, rho)[0] for p in candidates])
    jo = values.max()
    jstar = evaluate(P, r, optimal(P, r, H), H, rho)[0]
    counts = None
    rows = []
    attr = []
    snapshots = []
    allcounts = []
    for n in LEVELS:
        counts = acquire(P, n, rng, counts)
        Ph = fit(counts, support)
        allcounts.append(counts.copy())
        chosen = int(np.argmax([evaluate(Ph, r, p, H, rho)[0] for p in candidates]))
        jd = values[chosen]
        agent = jstar - jo
        effect = jo - jd
        attr.append(
            dict(
                world=wid,
                family=fam,
                H=H,
                n=n,
                queries=int(counts.sum()),
                deployed=jd,
                oracle=jo,
                optimum=jstar,
                agent=agent,
                effect=effect,
                identity=abs(jstar - jd - agent - effect),
            )
        )
        jp = evaluate(Ph, r, base, H, rho)[0]
        plan = optimal(Ph, r, H)
        j, jh, g, gh, bv, bg, tv, v, vh, mu = exact_radius(P, Ph, base, r, H, rho)
        # Local teaching test uses the exact expectation over learned dynamics.
        # It is a model-based parameter update, with no true gradient input.
        for scale in [0.25, 1.0, 4.0]:
            candidate = softmax(theta + scale * H * gh / (np.linalg.norm(gh) + 1e-12))
            jc, jhc, _, _, bvc, _, _, _, _, _ = exact_radius(
                P, Ph, candidate, r, H, rho
            )
            U = uncertainty(counts, H, base, Ph, r, rho) + uncertainty(
                counts, H, candidate, Ph, r, rho
            )
            B = feasible_radius(counts, Ph, support, base, r, H, rho) + feasible_radius(
                counts, Ph, support, candidate, r, H, rho
            )
            rows.append(
                dict(
                    world=wid,
                    family=fam,
                    H=H,
                    n=n,
                    mode="teaching",
                    scale=scale,
                    queries=int(counts.sum()),
                    pred=jhc - jp,
                    true=jc - j0,
                    u=U,
                    cert=B,
                    radius=bv + bvc,
                    tv=tv,
                    value_error=abs(j - jh),
                    value_bound=bv,
                    grad_error=float(np.linalg.norm(g - gh)),
                    grad_bound=bg,
                    cosine=float(
                        np.sum(g * gh)
                        / (np.linalg.norm(g) * np.linalg.norm(gh) + 1e-30)
                    ),
                    gradient_norm=float(np.linalg.norm(gh)),
                )
            )
        for scale in [0.25, 0.5, 1.0]:
            candidate = (1 - scale) * base + scale * plan
            jc = evaluate(P, r, candidate, H, rho)[0]
            jhc = evaluate(Ph, r, candidate, H, rho)[0]
            _, _, vhc, _ = evaluate(Ph, r, candidate, H, rho)
            _, _, _, muc = evaluate(P, r, candidate, H, rho)
            tvrow = np.abs(P - Ph).sum(-1) / 2
            bvc = sum(np.ptp(vhc[t + 1]) * np.sum(muc[t] * tvrow) for t in range(H))
            U = uncertainty(counts, H, base, Ph, r, rho) + uncertainty(
                counts, H, candidate, Ph, r, rho
            )
            B = feasible_radius(counts, Ph, support, base, r, H, rho) + feasible_radius(
                counts, Ph, support, candidate, r, H, rho
            )
            rows.append(
                dict(
                    world=wid,
                    family=fam,
                    H=H,
                    n=n,
                    mode="planning",
                    scale=scale,
                    queries=int(counts.sum()),
                    pred=jhc - jp,
                    true=jc - j0,
                    u=U,
                    cert=B,
                    radius=bv + bvc,
                    tv=tv,
                    value_error=abs(j - jh),
                    value_bound=bv,
                    grad_error=float(np.linalg.norm(g - gh)),
                    grad_bound=bg,
                    cosine=float(
                        np.sum(g * gh)
                        / (np.linalg.norm(g) * np.linalg.norm(gh) + 1e-30)
                    ),
                    gradient_norm=float(np.linalg.norm(gh)),
                )
            )
        if n in [4, 5, 32, 200, 2048]:
            snapshots.append((n, counts.copy()))
    # Repeated active evidence acquisition on a fixed deployed snapshot n=5.
    dep = next(x for x in attr if x["n"] == 5)
    depcounts = next(c for n, c in snapshots if n == 5)
    Ph = fit(depcounts, support)
    chosen = int(np.argmax([evaluate(Ph, r, p, H, rho)[0] for p in candidates]))
    audit = None
    auditcounts = []
    for n in LEVELS:
        audit = acquire(P, n, rng, audit)
        Pa = fit(audit, support)
        auditcounts.append(audit.copy())
        av = np.array([evaluate(Pa, r, p, H, rho)[0] for p in candidates])
        estimated = av.max() - av[chosen]
        attr.append(
            dict(
                world=wid,
                family=fam,
                H=H,
                n=-n,
                queries=int(audit.sum()),
                deployed=dep["deployed"],
                oracle=dep["oracle"],
                optimum=jstar,
                agent=estimated,
                effect=dep["effect"],
                identity=abs(estimated - dep["effect"]),
            )
        )
    # independent finite difference check at a learned-data snapshot
    eps = 1e-5
    coord = (wid % S, wid % A)
    pi = base
    g = evaluate(P, r, pi, H, rho, True)[1]
    thp = theta.copy()
    thm = theta.copy()
    thp[coord] += eps
    thm[coord] -= eps
    fd = (
        evaluate(P, r, softmax(thp), H, rho)[0]
        - evaluate(P, r, softmax(thm), H, rho)[0]
    ) / (2 * eps)
    archive = ROOT / "checkpoints"
    archive.mkdir(exist_ok=True)
    np.savez_compressed(
        archive / f"world_{wid}.npz",
        P=P,
        r=r,
        rho=rho,
        H=H,
        reference_counts=reference_counts,
        base=base,
        candidates=np.array(candidates),
        counts=np.array(allcounts),
        audit_counts=np.array(auditcounts),
        levels=np.array(LEVELS),
    )
    return rows, attr, dict(world=wid, fd_error=abs(fd - g[coord]))


def online_one(arg):
    wid, method = arg
    P, r, rho, H, fam = world(wid)
    support = P > 0
    rng = np.random.default_rng(7137 + wid * 113)
    counts = acquire(P, 1, rng)
    theta = np.zeros((S, A))
    rows = []
    total = int(counts.sum())
    harm = accepted = attempts = 0
    audit_queries = 0
    saved_counts = []
    saved_theta = []
    # Evidence at each row is reusable; budget includes every collected transition.
    for cycle in range(81):
        Ph = fit(counts, support)
        pi = softmax(theta)
        val, g, _, _ = evaluate(Ph, r, pi, H, rho, True)
        candidate = softmax(theta + 2 * H * g / (np.linalg.norm(g) + 1e-12))
        pred = evaluate(Ph, r, candidate, H, rho)[0] - val
        # Bootstrap disagreement is an empirical gate, not a TV confidence set.
        contrasts = []
        for e in range(12):
            Pb = np.zeros_like(P)
            for s in range(S):
                for a in range(A):
                    dest = np.flatnonzero(support[s, a])
                    Pb[s, a, dest] = rng.dirichlet(counts[s, a, dest] + 0.5)
            contrasts.append(
                evaluate(Pb, r, candidate, H, rho)[0] - evaluate(Pb, r, pi, H, rho)[0]
            )
        allowance = 1.645 * np.std(contrasts, ddof=1)
        qualified = pred > allowance
        before = evaluate(P, r, pi, H, rho)[0]
        after = evaluate(P, r, candidate, H, rho)[0]
        if cycle > 0:
            attempts += 1
            if method == "Ungated" or qualified:
                accepted += 1
                harm += int(after < before - 1e-10)
                theta = np.log(np.maximum(candidate, 1e-30))
                before = after
        # All methods pay exactly 64 real queries per round; routing chooses rows.
        rows.append(
            dict(
                world=wid,
                family=fam,
                H=H,
                method=method,
                cycle=cycle,
                queries=total,
                return_value=before,
                model_tv=float(np.mean(abs(P - Ph).sum(-1) / 2)),
                accepted=accepted,
                harm=harm,
                attempts=attempts,
                pred=pred,
                allowance=allowance,
                qualified=int(qualified),
                imagination_evaluations=(cycle + 1) * 26,
            )
        )
        saved_counts.append(counts.copy())
        saved_theta.append(theta.copy())
        if cycle == 80:
            break
        nrow = counts.sum(-1)
        if method == "Dual gate":
            # Policy-relevant acquisition; 20% uniform coverage remains mandatory.
            _, _, v, mu = evaluate(Ph, r, pi, H, rho)
            _, _, vc, muc = evaluate(Ph, r, candidate, H, rho)
            score = ((mu + muc).sum(0) + 0.01) / np.sqrt(nrow + 1)
            probs = 0.2 / (S * A) + 0.8 * score.ravel() / score.sum()
        else:
            probs = np.ones(S * A) / (S * A)
        alloc = rng.multinomial(64, probs)
        for k, num in enumerate(alloc):
            s, a = divmod(k, A)
            if num:
                counts[s, a] += rng.multinomial(int(num), P[s, a])
        total += 64
    archive = ROOT / "checkpoints"
    archive.mkdir(exist_ok=True)
    np.savez_compressed(
        archive / f"online_{wid}_{method.replace(' ', '_')}.npz",
        counts=np.array(saved_counts),
        theta=np.array(saved_theta),
        P=P,
        r=r,
        H=H,
        rho=rho,
    )
    return rows


def neural(gpu):
    import torch

    torch.set_num_threads(2)
    torch.cuda.set_device(gpu)
    device = f"cuda:{gpu}"
    rows = []
    losses = []
    # Each batched network has independent parameters; no information crosses worlds.
    ids = list(range(2000 + gpu * 24, 2024 + gpu * 24))
    for seed in [10, 20, 30]:
        for n in [5, 32, 200]:
            torch.manual_seed(seed)
            Ps = []
            Cs = []
            supports = []
            bases = []
            for wid in ids:
                P, r, rho, H, f = world(wid)
                rng = np.random.default_rng(80891 + wid * 11)
                ref = acquire(P, 32, rng)
                base = stationary(fit(ref, P > 0), r, H, rho)
                c = acquire(P, n, rng)
                Ps.append(P)
                Cs.append(c)
                supports.append(P > 0)
                bases.append(base)
            W = len(ids)
            X = np.concatenate(
                [np.repeat(np.eye(S), A, axis=0), np.tile(np.eye(A), (S, 1))], axis=1
            )
            x = torch.tensor(X, dtype=torch.float32, device=device)[None].expand(
                W, -1, -1
            )
            counts = torch.tensor(
                np.array(Cs).reshape(W, S * A, S), dtype=torch.float32, device=device
            )
            mask = torch.tensor(np.array(supports).reshape(W, S * A, S), device=device)
            w1 = torch.nn.Parameter(torch.randn(W, S + A, 64, device=device) * 0.15)
            b1 = torch.nn.Parameter(torch.zeros(W, 1, 64, device=device))
            w2 = torch.nn.Parameter(torch.randn(W, 64, S, device=device) * 0.1)
            b2 = torch.nn.Parameter(torch.zeros(W, 1, S, device=device))
            optimizer = torch.optim.Adam([w1, b1, w2, b2], lr=0.01)
            for epoch in range(401):
                logits = torch.bmm(torch.tanh(torch.bmm(x, w1) + b1), w2) + b2
                logp = torch.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
                loss = -(counts * logp).sum((1, 2)) / counts.sum((1, 2))
                if epoch % 20 == 0:
                    for i, wid in enumerate(ids):
                        losses.append(
                            dict(
                                world=wid,
                                seed=seed,
                                n=n,
                                epoch=epoch,
                                loss=float(loss[i].detach()),
                            )
                        )
                if epoch < 400:
                    optimizer.zero_grad()
                    loss.sum().backward()
                    optimizer.step()
            models = logp.exp().detach().cpu().numpy().reshape(W, S, A, S)
            archive = ROOT / "checkpoints"
            archive.mkdir(exist_ok=True)
            np.savez_compressed(
                archive / f"neural_gpu{gpu}_seed{seed}_n{n}.npz",
                worlds=np.array(ids),
                counts=np.array(Cs),
                models=models,
                w1=w1.detach().cpu().numpy(),
                b1=b1.detach().cpu().numpy(),
                w2=w2.detach().cpu().numpy(),
                b2=b2.detach().cpu().numpy(),
            )
            for i, wid in enumerate(ids):
                P, r, rho, H, fam = world(wid)
                Ph = models[i].astype(float)
                Ph /= Ph.sum(-1, keepdims=True)
                base = bases[i]
                theta = np.log(base)
                j, jh, g, gh, bv, bg, tv, *_ = exact_radius(P, Ph, base, r, H, rho)
                for mode in ["planning", "teaching"]:
                    candidate = (
                        optimal(Ph, r, H)
                        if mode == "planning"
                        else softmax(theta + H * gh / (np.linalg.norm(gh) + 1e-12))
                    )
                    true = evaluate(P, r, candidate, H, rho)[0] - j
                    pred = evaluate(Ph, r, candidate, H, rho)[0] - jh
                    rows.append(
                        dict(
                            world=wid,
                            family=fam,
                            H=H,
                            n=n,
                            seed=seed,
                            mode=mode,
                            true=true,
                            pred=pred,
                            tv=tv,
                            cosine=float(
                                np.sum(g * gh)
                                / (np.linalg.norm(g) * np.linalg.norm(gh) + 1e-30)
                            ),
                            value_error=abs(j - jh),
                            value_bound=bv,
                            grad_error=float(np.linalg.norm(g - gh)),
                            grad_bound=bg,
                        )
                    )
            print("neural", gpu, seed, n, flush=True)
    savecsv(ROOT / "results" / f"neural_{gpu}.csv", rows)
    savecsv(ROOT / "results" / f"neural_loss_{gpu}.csv", losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", choices=["pilot", "main", "online", "neural"], default="pilot"
    )
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    start = time.time()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if args.mode == "neural":
        neural(args.gpu)
        return
    if args.mode == "online":
        jobs = [
            (wid, m)
            for wid in range(2300, 2336)
            for m in ["Ungated", "Uniform gate", "Dual gate"]
        ]
        rows = []
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i, result in enumerate(pool.map(online_one, jobs)):
                rows += result
                if i % 9 == 0:
                    print("online", i, len(jobs), flush=True)
        savecsv(out / "online.csv", rows)
    else:
        ids = (
            list(range(12))
            if args.mode == "pilot"
            else list(range(1000, 1080)) + list(range(2000, 2240))
        )
        rows = []
        attr = []
        checks = []
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i, (rr, aa, cc) in enumerate(pool.map(one_world, ids)):
                rows += rr
                attr += aa
                checks.append(cc)
                if i % 20 == 0:
                    print(args.mode, i, len(ids), flush=True)
        prefix = "pilot_" if args.mode == "pilot" else ""
        savecsv(out / (prefix + "requests.csv"), rows)
        savecsv(out / (prefix + "attribution.csv"), attr)
        savecsv(out / (prefix + "checks.csv"), checks)
        arr = np.array(
            [
                [
                    z["pred"],
                    z["true"],
                    z["value_error"] - z["value_bound"],
                    z["grad_error"] - z["grad_bound"],
                ]
                for z in rows
            ]
        )
        print(
            "requests",
            len(rows),
            "harm among positive",
            np.mean(arr[arr[:, 0] > 0, 1] < 0),
            "max bound excess",
            arr[:, 2:].max(0),
            flush=True,
        )
        assert arr[:, 2:].max() < 1e-8
        assert max(z["fd_error"] for z in checks) < 1e-7
    metadata = dict(
        mode=args.mode,
        seconds=time.time() - start,
        numpy=np.__version__,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        levels=LEVELS,
    )
    (out / (args.mode + "_manifest.json")).write_text(json.dumps(metadata, indent=2))
    print(metadata, flush=True)


if __name__ == "__main__":
    main()
