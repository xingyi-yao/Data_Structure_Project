from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(
    description="Rebuild the tables and figures from per-request records."
)
parser.add_argument(
    "--input", type=Path, default=Path(__file__).resolve().parent / "results"
)
parser.add_argument(
    "--output", type=Path, required=True, help="New directory for derived artifacts"
)
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=False)
t = pd.read_csv(args.input / "timings.csv")
s = pd.read_csv(args.input / "steps.csv")
assert len(t) == 432 and len(s) == 1890 and t.equal.all()
assert t.generated.eq(t.n).all()
assert s.groupby(["prompt", "mode", "round"]).ngroups == 42
assert s.rebuild.eq(s["mode"].ne("none") & s.step.ge(514 - s.prompt)).all()
assert s.loc[s.rebuild, "input_tokens"].eq(512).all()
assert t.groupby(["mode", "n"]).size().eq(12).all()
env = json.loads((args.input / "environment.json").read_text())
modes = ["none", "dynamic", "prealloc"]
colors = ["#305c87", "#d87827", "#279575"]
stats = (
    t.groupby(["mode", "n"])
    .ms.agg(
        median="median", q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75)
    )
    .reset_index()
)
stats.to_csv(out / "latency_summary.csv", index=False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, subset in zip(axes, [modes, modes[1:]]):
    for m in subset:
        a = stats[stats["mode"] == m]
        x = a.n.to_numpy()
        ax.plot(x, a["median"], ".-", label=m, color=colors[modes.index(m)])
        ax.fill_between(
            x,
            a.q1.to_numpy(),
            a.q3.to_numpy(),
            alpha=0.16,
            color=colors[modes.index(m)],
        )
    ax.axvline(34, color="grey", ls=":", label="First rebuild (cached modes)")
    ax.legend(fontsize=8)
    ax.set(xlabel="New tokens", ylabel="Total generation time (ms)")
axes[0].set_title("All three modes")
axes[1].set_title("Cached modes in detail")
fig.suptitle("480-token prompt, 512-token window | median and middle 50% of 12 runs")
save(fig, "01_latency")
pair = t[t.n.isin([42, 66])].pivot(
    index=["mode", "round"], columns="n", values=["ms", "order"]
)
p = pd.DataFrame(
    {
        "ms42": pair["ms"][42],
        "ms66": pair["ms"][66],
        "order42": pair["order"][42],
        "order66": pair["order"][66],
    }
).reset_index()
p["delta"] = p.ms66 - p.ms42
p["first42"] = p.order42 < p.order66
assert (p.order42 - p.order66).abs().eq(1).all() and p.groupby("mode").first42.sum().eq(
    6
).all()
p.to_csv(out / "paired.csv", index=False)
a = p[p["mode"] == "none"]
fig, ax = plt.subplots(figsize=(7, 4.5))
for key, c in [(True, colors[0]), (False, colors[1])]:
    for j, (_, r) in enumerate(a[a.first42 == key].iterrows()):
        ax.plot(
            [0, 1],
            [r.ms42, r.ms66],
            ".-",
            color=c,
            alpha=0.72,
            label=("42 first" if key else "66 first") if j == 0 else None,
        )
ax.set(
    xticks=[0, 1],
    xticklabels=["42 tokens", "66 tokens"],
    ylabel="Total time (ms)",
    title="No cache | twelve adjacent paired runs",
)
ax.legend()
save(fig, "02_paired")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
summary = []
for ax, (plen, bound) in zip(axes, [(480, 34), (496, 18)]):
    for m, c in zip(modes, colors):
        g = s[(s["mode"] == m) & (s.prompt == plen)]
        sub = g[g.step.between(bound - 4, bound + 4)]
        q = sub.groupby("step").ms.quantile([0.25, 0.5, 0.75]).unstack()
        ax.plot(q.index, q[0.5], ".-", label=m, color=c)
        ax.fill_between(
            q.index, q[0.25].to_numpy(), q[0.75].to_numpy(), color=c, alpha=0.15
        )
        records = []
        for _, h in g.groupby("round"):
            v = h.set_index("step")
            records.append(
                [
                    v.loc[2 : bound - 1, "ms"].median(),
                    v.loc[bound, "ms"] - v.loc[bound - 1, "ms"],
                    v.loc[bound:, "ms"].median(),
                    100 * v.loc[v.rebuild, "ms"].sum() / v.ms.sum(),
                ]
            )
        summary.append([plen, m, *np.median(records, axis=0)])
    ax.axvline(bound, ls=":", color="grey")
    ax.set(
        title=f"{plen}-token prompt | first rebuild at step {bound}",
        xlabel="Forward step",
        ylabel="Forward time (ms)",
    )
    ax.legend()
fig.suptitle("Boundary timing | median and middle 50% of seven requests")
save(fig, "03_boundary")
ss = pd.DataFrame(
    summary,
    columns=[
        "prompt",
        "mode",
        "within_ms",
        "boundary_jump_ms",
        "after_ms",
        "rebuild_forward_pct",
    ],
)
ss.to_csv(out / "step_summary.csv", index=False)
print(stats[stats.n.isin([16, 42, 66])].round(2).to_string(index=False))
print(a.groupby("first42").delta.agg(["min", "median", "max"]).round(2))
print(ss.round(2).to_string(index=False))
print(env["torch"], env["old_torch"], env["power"])
