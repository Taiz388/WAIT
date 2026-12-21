from analyze import *

paired = read("paired_attribution.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.3, 2.65))
means = []
lo = []
hi = []
mae = []
for n in LEVELS:
    rr = [x for x in paired if x["n"] == n]
    vals = [np.mean([x["correct"] for x in rr if x["pair"] == p]) for p in range(400)]
    m, l, h = interval(vals)
    means.append(m)
    lo.append(l)
    hi.append(h)
    mae.append(float(arr(rr, "error").mean()))
curve(
    axs[0],
    LEVELS,
    np.array(means) * 100,
    np.array(lo) * 100,
    np.array(hi) * 100,
    "Active verification",
    C[0],
)
axs[0].axhline(50, c=C[1], ls="--", label="Passive information limit")
axs[0].set(
    xscale="log",
    xlabel="Queries of the unobserved action",
    ylabel="Attribution accuracy (%)",
)
axs[0].legend(frameon=False)
for i, kind in enumerate([0, 1]):
    means2 = []
    los = []
    his = []
    for n in LEVELS:
        rr = [x for x in paired if x["n"] == n and x["kind"] == kind]
        m, l, h = interval(arr(rr, "error"))
        means2.append(m)
        los.append(l)
        his.append(h)
    curve(
        axs[1],
        LEVELS,
        means2,
        los,
        his,
        ["No positive model effect", "Positive model effect"][kind],
        C[i],
    )
axs[1].set(
    xscale="log",
    xlabel="Queries of the unobserved action",
    ylabel="Model-effect absolute error",
)
axs[1].legend(frameon=False)
for ax in axs:
    style(ax)
save(fig, "paired_attribution")
fig, ax = plt.subplots(figsize=(3.8, 2.7))
curve(
    ax,
    LEVELS,
    np.array(means) * 100,
    np.array(lo) * 100,
    np.array(hi) * 100,
    "Active evidence",
    C[0],
)
ax.axhline(50, c=C[1], ls="--", label="Passive limit")
ax.set(xscale="log", xlabel="Active action queries", ylabel="Attribution accuracy (%)")
ax.legend(frameon=False)
style(ax)
save(fig, "paired_main")
summary["paired"] = {
    "worlds": 800,
    "pairs": 400,
    "accuracy_first": means[0],
    "accuracy_last": means[-1],
    "mae_first": mae[0],
    "mae_last": mae[-1],
    "mae": mae,
    "accuracy": means,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
