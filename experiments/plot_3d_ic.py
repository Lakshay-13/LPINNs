"""Reproduce the 3D benchmark tables and paired comparisons from the audit CSVs."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import binomtest

F = "fourier_nonlinear_hotspot"
V = "vanilla_pinn"
P = "persistence"
EQS = {
    "compressible_ns_3d": "Compressible\nNavier–Stokes *",
    "gray_scott_3d": "Gray–Scott",
    "kuramoto_sivashinsky_3d": "Kuramoto–\nSivashinsky †",
    "cahn_hilliard_3d": "Cahn–Hilliard",
    "navier_stokes_cahn_hilliard_3d": "Navier–Stokes–\nCahn–Hilliard",
}
SOFT = {
    F: "Fourier\nnonlinear\nhotspot",
    "plain_nonlinear_sigmoid": "Plain\nnonlinear\nsigmoid",
    "nonlinear_hotspot_shape": "Nonlinear\nhotspot\nshape",
    "plain_gaussian_k1": "Plain\nGaussian\nK = 1",
    "double_gaussian_k2": "Double\nGaussian\nK = 2",
    "gaussian_envelope_control": "Gaussian\nenvelope",
    V: "Vanilla\nPINN",
    "rar_pinn": "RAR-PINN",
    "gpinn": "gPINN",
    "laaf_pinn": "LAAF-PINN",
}
COLUMNS = {("soft", m): name for m, name in SOFT.items()}
COLUMNS.update({("hard", F): SOFT[F], ("hard", V): SOFT[V]})
CONTROLS = {("control", P): "Repeat\ninitial\nfield", ("control", "constant"): "Initial\nspatial\nmean"}
INK, MUTED, GRID = "#14293f", "#435e76", "#c8d7e3"
RANKS = ["#00774e", "#1959bd", "#ad4e00"]
COLORS = {F: "#006f71", V: "#7751a3", P: "#536773"}
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def summarize(data):
    records = []
    for equation, group in data.groupby("equation", sort=False):
        for col in ("rmse_100000", "rmse_500000", "rmse_1000000", "full_future_rmse", "last_rmse"):
            methods = {**COLUMNS, **CONTROLS} if col in ("full_future_rmse", "last_rmse") else COLUMNS
            x = group.pivot(index="seed", columns=["regime", "method"], values=col)
            x = x[list(methods)]
            if x.shape[0] != 10 or not np.isfinite(x.values).all():
                raise ValueError(f"Incomplete comparison for {equation} {col}")
            ranks = x.mean().rank(method="min")
            for key in methods:
                y = x[key]
                records.append(dict(equation=equation, metric=col, regime=key[0], method=key[1],
                                    n=len(y), mean=y.mean(), sd=y.std(ddof=1), median=y.median(),
                                    rank=int(ranks[key]), wins_vs_hard_vanilla=int((y < x["hard", V]).sum())))
    return pd.DataFrame(records)


def paired(data, reload):
    records = []
    for equation in EQS:
        df = data[data.equation == equation]
        for col in ("rmse_1000000", "full_future_rmse", "last_rmse", "loss_10k", "unseen_pde", "seconds"):
            d = reload[reload.equation == equation].assign(regime="hard") if col == "unseen_pde" else df
            z = d.pivot(index="seed", columns=["regime", "method"], values=col)
            pairs = [(("hard", F), ("hard", V))]
            if col in ("rmse_1000000", "full_future_rmse", "last_rmse"):
                pairs += [(("soft", F), ("soft", V)), (("hard", V), ("soft", V)), (("hard", F), ("soft", F))]
            if col in ("full_future_rmse", "last_rmse"):
                pairs += [(("hard", m), ("control", P)) for m in (F, V)]
            for left, right in pairs:
                a, b = z[left], z[right]
                diff = (a - b).to_numpy()
                assert len(diff) == 10 and np.isfinite(diff).all()
                means = np.random.default_rng(20261231).choice(diff, (50000, len(diff))).mean(1)
                low, high = np.quantile(means, [.025, .975])
                wins = int((diff < 0).sum())
                count = int((diff != 0).sum())
                records.append(dict(equation=equation, metric=col, left="_".join(left), right="_".join(right),
                                    left_mean=a.mean(), right_mean=b.mean(), delta=diff.mean(),
                                    pct_delta=100 * (a.mean() / b.mean() - 1), lower_left=wins,
                                    ties=10-count, ci_low=low, ci_high=high,
                                    sign_p=binomtest(wins, count).pvalue if count else 1.0))
    return pd.DataFrame(records)


def save(fig, out, stem, pdf):
    fig.savefig(out / (stem + ".png"), dpi=180, facecolor="white")
    pdf.savefig(fig, facecolor="white")
    plt.close(fig)


def rank_chart(stats, future=False):
    methods = {**COLUMNS, **CONTROLS} if future else COLUMNS
    subset = stats[stats.metric == ("full_future_rmse" if future else "rmse_1000000")]
    width = 2.85 + 1.47 * len(methods)
    height = 8.9
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, text, size, color=INK, bold=False, ha="left"):
        ax.text(x, y, text, color=color, fontsize=size, fontweight="bold" if bold else "normal",
                ha=ha, va="center", linespacing=1.1)

    title = "Future-field RMSE by equation and method" if future else "Validation RMSE by equation and method"
    label(.27, .42, title + "  ·  3D benchmark", 23, bold=True)
    grid = "32³ grid, 20 times after the initial condition" if future else "8³ grid, all 21 times including the initial condition"
    label(.29, .95, f"Mean ± sample SD across 10 matched seeds at 1M steps.   {grid}.", 12.6, MUTED)
    for j, ordinal in enumerate(["1st lowest", "2nd lowest", "3rd lowest"]):
        label(width - 4.10 + j * 1.47, .95, ordinal, 12, RANKS[j], True, "center")
    x0, dx = 2.57, 1.47
    groups = [(0, 6, "SOFT IC   /   LOCALIZATION"), (6, 10, "SOFT IC   /   PINN CONTROLS"),
              (10, 12, "HARD IC   /   NEW")]
    if future:
        groups.append((12, 14, "NO TRAINING"))
    for a, b, group in groups:
        l, r = x0 + a * dx, x0 + b * dx
        label((l+r)/2, 1.50, group, 10.7, MUTED, True, "center")
        ax.plot([l+.08, r-.08], [1.71]*2, color="#819eb9", lw=1)
        if a:
            ax.plot([l, l], [1.83, 7.39], color=GRID, lw=.9)
    label(.29, 2.17, "Equation", 13.4, bold=True)
    for j, name in enumerate(methods.values()):
        label(x0+(j+.5)*dx, 2.16, name, 11.6, INK, True, "center")
    for i, (e, name) in enumerate(EQS.items()):
        y = 2.61 + .955 * (i+.5)
        label(.29, y, name, 12.6, INK, True)
        part = subset[subset.equation == e].set_index(["regime", "method"])
        for j, key in enumerate(methods):
            item = part.loc[key]
            rank = int(item["rank"])
            digits = [4, 5, 5, 5, 6][i]
            if item["mean"] >= 10:
                digits = 3
            for value, shift, size, base, prefix in [("mean", -.132, 13.9, INK, ""), ("sd", .154, 11.6, MUTED, "± ")]:
                label(x0+(j+.5)*dx, y+shift, prefix + f"{item[value]:.{digits}f}", size,
                      RANKS[rank-1] if rank <= 3 else base, rank <= 3, "center")
    for i in range(6):
        ax.plot([.29, width-.29], [2.61+i*.955]*2, lw=1 if i in (0, 5) else .55,
                color="#7594af" if i in (0, 5) else GRID)
    note = ("Controls repeat the initial field or its per-channel spatial mean. " if future else
            "All 600 fits are shown. ")
    label(.29, 7.77, note + "Ranks use unrounded means within each row. Soft and hard IC runs used different solver versions.", 11.6, MUTED)
    label(.29, 8.16, "*  Both hard-IC methods produced negative pressure and density on all 10 compressible-flow trajectories.", 11.6, INK)
    label(.29, 8.53, "†  The Kuramoto–Sivashinsky reference and training equations differ. Treat this row as a diagnostic only.", 11.6, INK)
    return fig


def paired_chart(data, reload):
    fig, axes = plt.subplots(1, 2, figsize=(15.3, 6.7))
    fig.subplots_adjust(left=.185, bottom=.21, right=.952, top=.735, wspace=.20)
    fig.text(.032, .913, "Lower residuals did not predict lower solution error", fontsize=22, weight="bold")
    fig.text(.033, .847, "Hard initial conditions  /  50 matched pairs  /  1M optimizer steps  /  each dot is one seed and trajectory", fontsize=12, color=MUTED)
    for ax, (df, col, title, span) in zip(axes, [(reload, "unseen_pde", "PDE residual MSE on fresh points", (-106, 8)),
                                               (data[data.regime == "hard"], "full_future_rmse", "Future-field RMSE on the 32³ grid", (-12, 21))]):
        ax.axvline(0, color="#607b92", linewidth=1, zorder=1)
        for i, eq in enumerate(EQS):
            a = df[df.equation == eq].pivot(index="seed", columns="method", values=col)
            x = (a[F] / a[V] - 1) * 100
            wins = int((x < 0).sum())
            for value, shift in zip(x, np.linspace(-.24, .24, 10)):
                ax.scatter(value, i+shift, s=31, c=COLORS[F if value < 0 else V], lw=0, alpha=.90)
            ax.text(1.02, i, f"{wins}/10", transform=ax.get_yaxis_transform(), va="center", fontsize=11,
                    weight="bold", color=INK)
        ax.set_xlim(*span)
        ax.set_yticks(range(5), [x.replace(" *", "") for x in EQS.values()] if ax is axes[0] else [""]*5, fontsize=11)
        ax.set_ylim(4.5, -.5)
        ax.set_title(title, fontsize=13.5, pad=15, weight="bold", loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="y", linewidth=.5, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
    fig.text(.032, .09, "Negative values favor Fourier. Positive values favor vanilla. Counts show Fourier wins. The two panels have different horizontal scales.", fontsize=11.6)
    fig.text(.032, .042, "†  The KS reference differs from the training PDE. Both hard-IC methods produced nonphysical compressible-flow predictions.", fontsize=11.0, color=MUTED)
    return fig


def progress_chart(data, temporal, hard):
    fig, axes = plt.subplots(2, 5, figsize=(18.4, 8.2))
    fig.subplots_adjust(left=.069, bottom=.167, right=.982, top=.787, hspace=.49, wspace=.32)
    fig.text(.024, .933, "Hard initial conditions  ·  learning curves and solution error", fontsize=22, weight="bold")
    fig.text(.026, .881, "Mean across 10 trajectories. The upper row uses the original validation grid. The lower row uses every saved spatial node.", fontsize=12.6, color=MUTED)
    for j, eq in enumerate(EQS):
        top, bottom = axes[:, j]
        top.set_title(list(EQS.values())[j].replace(" *", ""), weight="bold", fontsize=12.3, pad=9)
        for m in [V, F, P]:
            color = COLORS[m]
            if m != P:
                vals = []
                for f in sorted((hard / eq / m).glob("seed_*/validation_history.csv")):
                    v = pd.read_csv(f)
                    assert len(v) == 100
                    vals.append(v.rmse.to_numpy())
                assert len(vals) == 10
                top.plot(v.optimizer_step / 1e6, np.mean(vals, 0), color=color, lw=1.65)
            else:
                y = data[(data.method == m) & (data.equation == eq)].replay_rmse.mean()
                top.axhline(y, ls="--", lw=1.5, color=color)
            sub = temporal[(temporal.method == m) & (temporal.equation == eq) & (temporal.regime != "soft")]
            z = sub.groupby("time_index").rmse.mean()
            bottom.plot(z.index/20, z.values, ls="--" if m == P else "-", lw=1.65, color=color)
        for ax in [top, bottom]:
            ax.set_xlim(0, 1)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.grid(axis="y", color=GRID, lw=.65)
            ax.tick_params(length=0, pad=5, labelsize=10)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.set_xlabel("Optimizer steps (millions)" if ax is top else "Fraction of time horizon", labelpad=6)
        bottom.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Validation RMSE", fontsize=12)
    axes[1, 0].set_ylabel("Field RMSE at 1M steps", fontsize=12)
    fig.legend(handles=[Line2D([0], [0], color=COLORS[m], lw=2, ls="--" if m == P else "-", label=name)
                        for m, name in [(F, "Fourier nonlinear hotspot"), (V, "Vanilla PINN"), (P, "Repeat initial field")]],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .057), fontsize=12)
    fig.text(.026, .032, "†  KS is diagnostic only. Compressible flow fails positivity. Overlap with the dashed curve indicates little improvement over the initial field.", color=MUTED, fontsize=11)
    return fig


def divergence_chart(hard):
    fig, axes = plt.subplots(1, 2, figsize=(15.3, 6.7))
    fig.subplots_adjust(left=.07, right=.96, top=.738, bottom=.255, wspace=.23)
    fig.text(.032, .912, "Cahn–Hilliard  ·  lower training loss, higher prediction error", fontsize=21, weight="bold")
    fig.text(.033, .847, "Hard initial conditions  /  10 matched trajectories  /  means over seeds  /  lower is better on both axes", fontsize=12, color=MUTED)
    for method in (F, V):
        losses, errors = [], []
        folders = sorted((hard / "cahn_hilliard_3d" / method).glob("seed_*"))
        assert len(folders) == 10
        for folder in folders:
            records = np.memmap(folder / "loss_history.bin", dtype="i4,6f4", mode="r")
            losses.append(records["f1"][:, 0].reshape(1000, 1000).mean(1, dtype=np.float64))
            errors.append(pd.read_csv(folder / "validation_history.csv").rmse.to_numpy())
        for ax, series in zip(axes, (losses, errors)):
            x = np.arange(1, len(series[0])+1) / len(series[0])
            y = np.mean(series, axis=0)
            ax.plot(x, y, c=COLORS[method], lw=1.1 if ax is axes[0] else 2)
            ax.scatter([x[0], x[-1]], [y[0], y[-1]], c=COLORS[method], s=30, zorder=4)
    for ax, title in zip(axes, ("Total objective  ·  1,000-step bins", "Validation RMSE  ·  every 10,000 steps")):
        ax.set_title(title, loc="left", weight="bold", pad=13, fontsize=14)
        ax.set_xlabel("Optimizer steps (millions)", fontsize=11, labelpad=8)
        ax.set_xlim(-.012, 1.012)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=11)
    fig.legend(handles=[Line2D([0], [0], color=COLORS[m], lw=2.5, label=name)
                        for m, name in [(F, "Fourier nonlinear hotspot"), (V, "Vanilla PINN")]],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .087), fontsize=12)
    fig.text(.032, .046, "All 10 Fourier runs reached their best recorded RMSE at the first validation. The mean rose from 0.3531 at 10k to 0.4136 at 1M.", fontsize=11.5)
    return fig


def best_gate_chart(data, out):
    """Show the descriptive minimum for each family and its paired record."""
    rows = []
    for eq in EQS:
        x = data[data.equation == eq].pivot(index="seed", columns=["regime", "method"],
                                             values="full_future_rmse")
        gates = [k for k in COLUMNS if k[1] in list(SOFT)[:6]]
        controls = [k for k in COLUMNS if k not in gates]
        gate = x[gates].mean().idxmin()
        control = x[controls].mean().idxmin()
        lead, other, static = x[gate], x[control], x["control", P]
        rows.append(dict(equation=eq, gate=" ".join(gate), control=" ".join(control),
                         gate_mean=lead.mean(), control_mean=other.mean(), persistence_mean=static.mean(),
                         vs_control=100*(lead.mean()/other.mean()-1),
                         vs_persistence=100*(lead.mean()/static.mean()-1),
                         wins_control=int((lead < other).sum()), wins_persistence=int((lead < static).sum())))
    pd.DataFrame(rows).to_csv(out / "best_localization.csv", index=False)
    fig = plt.figure(figsize=(15.8, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 15.8), ylim=(7.5, 0))
    ax.axis("off")

    def text(x, y, value, size=13, color=INK, bold=False, align="left"):
        ax.text(x, y, value, color=color, fontsize=size, ha=align, va="center",
                weight="bold" if bold else "normal", linespacing=1.17)

    text(.30, .40, "Which localization method performed best?", 23, bold=True)
    text(.31, .91, "Future RMSE on all 32³ nodes  /  20 times after the initial field  /  10 matched trajectories  /  1M steps", 13, MUTED)
    for x, title in [(.31, "Equation"), (3.18, "Best gate"), (6.32, "Best ungated PINN")]:
        text(x, 1.55, title, 12.5, MUTED, True)
    text(10.95, 1.55, "vs. ungated PINN", 12.5, MUTED, True, "center")
    text(14.02, 1.55, "vs. initial field", 12.5, MUTED, True, "center")
    names = {F: "Fourier hotspot", "plain_gaussian_k1": "Single Gaussian",
             "double_gaussian_k2": "Double Gaussian", V: "Vanilla PINN"}
    for i, row in enumerate(rows):
        y = 2.25 + .87*i
        ax.plot([.31, 15.48], [y-.435]*2, lw=.8, color=GRID)
        text(.31, y, EQS[row["equation"]], 12.7, bold=True)
        for x, key in [(3.18, "gate"), (6.32, "control")]:
            regime, method = row[key].split()
            text(x, y-.12, names.get(method, SOFT[method].replace("\n", " ")), 13, bold=True)
            text(x, y+.15, regime.capitalize() + " IC  ·  " + format(row[key+"_mean"], ".6f"), 11.5, MUTED)
        for x, key in [(10.95, "control"), (14.02, "persistence")]:
            diff = row["vs_"+key]
            color = RANKS[0] if diff < 0 else RANKS[2]
            text(x, y-.12, f"{abs(diff):.2f}% " + ("lower" if diff < 0 else "higher"), 14, color, True, "center")
            text(x, y+.15, f"Gate wins {row['wins_'+key]}/10", 11.5, MUTED, False, "center")
    ax.plot([.31, 15.48], [6.165]*2, lw=.9, color="#809cb2")
    text(.31, 6.51, "Lower favors the gate. Each row compares the best mean in each family, selected on these same trajectories.", 11.8, MUTED)
    text(.31, 6.88, "*  Both hard-IC models failed positivity on compressible flow. Solver versions differ between the soft and hard runs.", 11.7)
    text(.31, 7.23, "†  KS is diagnostic only. The training equation differs from the reference generator.", 11.7)
    return fig


def main(out, hard):
    df = pd.read_csv(out / "audit_per_seed.csv")
    reload = pd.read_csv(out / "nexde_reload.csv")
    time = pd.read_csv(out / "time_rmse.csv")
    stats = summarize(df)
    stats.to_csv(out / "ranked_statistics.csv", index=False)
    pairs = paired(df, reload)
    pairs.to_csv(out / "paired_comparisons.csv", index=False)
    with PdfPages(out / "3D_benchmark.pdf") as pdf:
        save(rank_chart(stats), out, "validation_rmse_rank_table", pdf)
        save(best_gate_chart(df, out), out, "best_localization", pdf)
        save(rank_chart(stats, future=True), out, "future_rmse_rank_table", pdf)
        save(paired_chart(df, reload), out, "paired_residual_and_error", pdf)
        save(progress_chart(df, time, hard), out, "validation_and_time", pdf)
        save(divergence_chart(hard), out, "cahn_hilliard_loss_vs_error", pdf)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
