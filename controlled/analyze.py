"""Produce every figure from recorded measurements; resample whole worlds."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run import LEVELS, savecsv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.5,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.7,
        "pdf.fonttype": 42,
        "savefig.dpi": 220,
    }
)
C = ["#246B99", "#D17C36", "#369082", "#A45A75"]
rng = np.random.default_rng(1908)


def read(name):
    with (OUT / name).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            try:
                row[k] = float(v)
            except ValueError:
                pass
    return rows


def arr(rows, k):
    return np.array([x[k] for x in rows])


def save(fig, name):
    fig.tight_layout(pad=0.6, w_pad=1.8)
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / (name + ".png"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def style(ax):
    ax.grid(alpha=0.16)
    ax.set_axisbelow(True)


def interval(values):
    x = np.asarray(values)
    means = np.mean(x[rng.integers(len(x), size=(500, len(x)))], axis=1)
    return (
        float(x.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def curve(ax, x, means, lo, hi, label, color):
    ax.plot(x, means, "o-", ms=3, label=label, color=color)
    ax.fill_between(x, lo, hi, color=color, alpha=0.13)


rows = read("requests.csv")
test = [x for x in rows if x["world"] >= 2000]
cal = [x for x in rows if x["world"] < 2000]
summary = {
    "test_worlds": len(set(arr(test, "world"))),
    "test_requests": len(test),
    "families": {},
}
thresholds = {}
metrics = []
for mode in ["planning", "teaching"]:
    cc = [x for x in cal if x["mode"] == mode]
    # Per-world maximum across nested sizes and request scales: no independence
    # assumption for the 48 correlated requests within one world.
    scores = []
    for w in sorted(set(arr(cc, "world"))):
        rr = [x for x in cc if x["world"] == w]
        scores.append(max(abs(x["pred"] - x["true"]) / x["u"] for x in rr))
    q = float(
        np.sort(scores)[min(len(scores) - 1, int(np.ceil((len(scores) + 1) * 0.9)) - 1)]
    )
    unc = float(np.quantile(arr(cc, "u"), 0.4))
    thresholds[mode] = {"q": q, "unc": unc}
    tt = [x for x in test if x["mode"] == mode]
    p = arr(tt, "pred")
    y = arr(tt, "true")
    u = arr(tt, "u")
    for name, mask in [
        ("Always", p > 0),
        ("UNC", (p > 0) & (u <= unc)),
        ("DF-Emp", p > q * u),
        ("DF-Cert", p > arr(tt, "cert")),
        ("Oracle", y > 0),
    ]:
        metrics.append(
            dict(
                mode=mode,
                method=name,
                count=int(mask.sum()),
                acceptance=float(mask.mean()),
                harm=float(np.mean(y[mask] < -1e-10)) if mask.any() else None,
                gain=float(np.sum(y[mask]) / len(y)),
                benefit_retention=float(np.sum(mask & (y > 0)) / np.sum(y > 0)),
            )
        )
    summary[mode] = [x for x in metrics if x["mode"] == mode]
    # Selection curves use precisely the same positive-imagination proposal pool.
    ix = np.flatnonzero(p > 0)
    fracs = np.linspace(0.05, 1, 20)
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    for name, score, color in [
        ("Advantage", p, C[1]),
        ("Uncertainty", -u, C[0]),
        ("Advantage / error", p / u, C[2]),
    ]:
        order = ix[np.argsort(-score[ix], kind="stable")]
        risks = []
        for frac in fracs:
            selected = order[: max(1, round(frac * len(order)))]
            risks.append(100 * np.mean(y[selected] < -1e-10))
        ax.plot(fracs * 100, risks, "o-", ms=3, label=name, color=color)
    ax.set(xlabel="Accepted proposals (%)", ylabel="Harm (%)")
    ax.legend(frameon=False)
    style(ax)
    save(fig, "risk_" + mode)
    # Scatter every full-scale request: individual observations, no jitter.
    ss = [x for x in tt if x["scale"] == 1]
    xp = arr(ss, "pred")
    yt = arr(ss, "true")
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    pos = yt >= 0
    ax.scatter(
        xp[pos], yt[pos], s=6, alpha=0.22, c=C[0], rasterized=True, label="Non-harmful"
    )
    ax.scatter(
        xp[~pos], yt[~pos], s=9, alpha=0.55, c=C[3], rasterized=True, label="Harmful"
    )
    bound = max(abs(xp).max(), abs(yt).max())
    ax.plot([-bound, bound], [-bound, bound], ":", c=".6", lw=1)
    ax.axhline(0, c=".3", lw=0.7)
    ax.axvline(0, c=".3", lw=0.7)
    if mode == "teaching":
        ax.set(xlabel="Imagined policy gain", ylabel="True policy gain")
    else:
        ax.set(xlabel="Imagined return change", ylabel="True return change")
    ax.legend(frameon=False)
    style(ax)
    save(fig, "scatter_" + mode)
    for fam in ["sparse", "chain", "grid"]:
        subset = [x for x in tt if x["family"] == fam]
        summary["families"][mode + "_" + fam] = {
            "requests": len(subset),
            "harm": float(np.mean(arr(subset, "true") < 0)),
        }
    fig, axs = plt.subplots(1, 2, figsize=(7.3, 2.6))
    for name, color in [("Always", C[1]), ("UNC", C[0]), ("DF-Emp", C[2])]:
        means = []
        los = []
        his = []
        coverage = []
        for n in LEVELS:
            rr = [x for x in tt if x["n"] == n]
            pp = arr(rr, "pred")
            uu = arr(rr, "u")
            yy = arr(rr, "true")
            ww = arr(rr, "world")
            mm = pp > 0
            if name == "UNC":
                mm &= uu <= unc
            if name == "DF-Emp":
                mm &= pp > q * uu
            wg = [
                np.mean(np.where(mm[ww == w], yy[ww == w], 0)) for w in sorted(set(ww))
            ]
            m, l, h = interval(wg)
            means.append(m)
            los.append(l)
            his.append(h)
            coverage.append(mm.mean() * 100)
        curve(axs[0], LEVELS, means, los, his, name, color)
        axs[1].plot(LEVELS, coverage, "o-", ms=3, label=name, color=color)
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("Nominal transitions per row")
        style(ax)
    axs[0].set_ylabel("Mean deployed return change")
    axs[1].set_ylabel("Acceptance (%)")
    axs[0].legend(frameon=False)
    save(fig, "data_" + mode)

savecsv(OUT / "gate_metrics.csv", metrics)
(OUT / "calibration.json").write_text(json.dumps(thresholds, indent=2))
attr = read("attribution.csv")
aa = [x for x in attr if x["world"] >= 2000 and x["n"] > 0]
audit = [x for x in attr if x["world"] >= 2000 and x["n"] < 0]
fig, axs = plt.subplots(1, 2, figsize=(7.3, 2.7))
ss = [x for x in aa if x["n"] == 5]
for i, fam in enumerate(["sparse", "chain", "grid"]):
    r = [x for x in ss if x["family"] == fam]
    axs[0].scatter(
        arr(r, "deployed"), arr(r, "effect"), s=15, alpha=0.65, label=fam, color=C[i]
    )
axs[0].set(xlabel="Deployed return", ylabel="Oracle model-replacement benefit")
axs[0].legend(frameon=False)
for i, fam in enumerate(["sparse", "chain", "grid"]):
    means = []
    lo = []
    hi = []
    for n in LEVELS:
        r = [x for x in audit if x["n"] == -n and x["family"] == fam]
        m, l, h = interval(arr(r, "identity"))
        means.append(m)
        lo.append(l)
        hi.append(h)
    curve(axs[1], LEVELS, means, lo, hi, fam, C[i])
axs[1].set(
    xscale="log",
    xlabel="Active transitions per row",
    ylabel="Model-effect absolute error",
)
for ax in axs:
    style(ax)
save(fig, "attribution")
summary["attribution"] = {
    "nonzero_effect_fraction": float(np.mean(arr(ss, "effect") > 1e-10)),
    "mean_effect": float(arr(ss, "effect").mean()),
    "max_identity_error": float(arr(aa, "identity").max()),
    "audit_mae_first": float(np.mean([x["identity"] for x in audit if x["n"] == -1])),
    "audit_mae_last": float(np.mean([x["identity"] for x in audit if x["n"] == -2048])),
}

rr = [x for x in test if x["mode"] == "teaching" and x["scale"] == 1]
fig, axs = plt.subplots(1, 2, figsize=(7.3, 2.7))
for i, fam in enumerate(["sparse", "chain", "grid"]):
    mm = []
    lo = []
    hi = []
    hh = []
    for n in LEVELS:
        a = [x for x in rr if x["n"] == n and x["family"] == fam]
        m, l, h = interval(arr(a, "cosine"))
        mm.append(m)
        lo.append(l)
        hi.append(h)
        hh.append(100 * np.mean(arr(a, "cosine") < 0))
    curve(axs[0], LEVELS, mm, lo, hi, fam, C[i])
    axs[1].plot(LEVELS, hh, "o-", ms=3, color=C[i])
for ax in axs:
    ax.set_xscale("log")
    ax.set_xlabel("Nominal transitions per row")
    style(ax)
axs[0].set_ylabel("True / imagined gradient cosine")
axs[1].set_ylabel("Opposed gradient directions (%)")
axs[0].legend(frameon=False)
save(fig, "gradients")
summary["bounds"] = {
    "max_value_ratio": float(np.max(arr(rr, "value_error") / arr(rr, "value_bound"))),
    "max_gradient_ratio": float(np.max(arr(rr, "grad_error") / arr(rr, "grad_bound"))),
    "value_violations": int(
        np.sum(arr(test, "value_error") > arr(test, "value_bound") + 1e-9)
    ),
    "gradient_violations": int(
        np.sum(arr(test, "grad_error") > arr(test, "grad_bound") + 1e-9)
    ),
    "contrast_violations": int(
        np.sum(abs(arr(test, "pred") - arr(test, "true")) > arr(test, "radius") + 1e-9)
    ),
    "max_fd_error": max(x["fd_error"] for x in read("checks.csv")),
}
assert not any(
    summary["bounds"][x]
    for x in ["value_violations", "gradient_violations", "contrast_violations"]
)
fig, axs = plt.subplots(1, 2, figsize=(7.3, 2.6))
for ax, field, bound in zip(
    axs, ["value_error", "grad_error"], ["value_bound", "grad_bound"]
):
    for i, fam in enumerate(["sparse", "chain", "grid"]):
        a = [x for x in rr if x["family"] == fam]
        ax.scatter(
            arr(a, bound),
            arr(a, field),
            s=4,
            alpha=0.2,
            c=C[i],
            rasterized=True,
            label=fam,
        )
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], ":", c=".4")
    ax.set(xlabel="Theorem radius", ylabel="Measured error")
    style(ax)
axs[0].legend(frameon=False)
save(fig, "bounds")

online = read("online.csv")
online_metrics = []
fig, axs = plt.subplots(1, 3, figsize=(10.7, 2.8))
for ax, fam in zip(axs, ["sparse", "chain", "grid"]):
    for i, method in enumerate(["Ungated", "Uniform gate", "Dual gate"]):
        r = [x for x in online if x["method"] == method and x["family"] == fam]
        ids = sorted(set(arr(r, "world")))
        curves = np.array(
            [
                [
                    z["return_value"]
                    for z in sorted(
                        [x for x in r if x["world"] == w], key=lambda z: z["cycle"]
                    )
                ]
                for w in ids
            ]
        )
        xx = np.array([x["queries"] for x in r if x["world"] == ids[0]])
        means = curves.mean(0)
        lo = np.quantile(curves, 0.25, axis=0)
        hi = np.quantile(curves, 0.75, axis=0)
        for cc in curves:
            ax.plot(xx, cc, c=C[i], alpha=0.08, lw=0.5)
        ax.plot(xx, means, c=C[i], label=method)
        ax.fill_between(xx, lo, hi, color=C[i], alpha=0.12)
        ends = [x for x in r if x["cycle"] == 80]
        auc = np.trapezoid(curves, xx, axis=1) / (xx[-1] - xx[0])
        online_metrics.append(
            dict(
                family=fam,
                method=method,
                worlds=len(ids),
                final=float(means[-1]),
                final_sd=float(curves[:, -1].std(ddof=1)),
                auc=float(auc.mean()),
                auc_sd=float(auc.std(ddof=1)),
                harm=int(arr(ends, "harm").sum()),
                accepted=int(arr(ends, "accepted").sum()),
                queries=int(xx[-1]),
            )
        )
    ax.set(xlabel="Real transition queries", ylabel="True return")
    style(ax)
axs[0].legend(frameon=False)
save(fig, "online")
summary["online"] = online_metrics
savecsv(OUT / "online_metrics.csv", online_metrics)

neural = read("neural_0.csv") + read("neural_1.csv")
neural_metrics = []
fig, axs = plt.subplots(1, 2, figsize=(7.3, 2.7))
for ax, mode in zip(axs, ["planning", "teaching"]):
    for i, seed in enumerate([10, 20, 30]):
        means = []
        for n in [5, 32, 200]:
            z = [
                x
                for x in neural
                if x["mode"] == mode and x["seed"] == seed and x["n"] == n
            ]
            means.append(np.mean(arr(z, "true")))
            neural_metrics.append(
                dict(
                    mode=mode,
                    seed=seed,
                    n=n,
                    requests=len(z),
                    gain=float(np.mean(arr(z, "true"))),
                    harm=float(np.mean(arr(z, "true") < 0)),
                )
            )
        ax.plot([5, 32, 200], means, "o-", c=C[i], label="Seed " + str(seed))
    ax.set(
        xscale="log",
        xlabel="Nominal transitions per row",
        ylabel="Mean true return change",
    )
    style(ax)
axs[0].legend(frameon=False)
save(fig, "neural")
summary["neural"] = neural_metrics
summary["neural_bounds"] = {
    k: int(sum(x[a] > x[b] + 1e-7 for x in neural))
    for k, a, b in [
        ("value_violations", "value_error", "value_bound"),
        ("gradient_violations", "grad_error", "grad_bound"),
    ]
}
assert sum(summary["neural_bounds"].values()) == 0
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
