import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
C1, C2 = "#257de0", "#f47230"          # Type I, Type II (fixed slots)
alphas, powers = [0.01, 0.05, 0.10], [0.95, 0.90, 0.80]
c = np.linspace(0.0005, 0.25, 600)      # p-value threshold: reject if p <= c

def type2(c, ncp):
    z = norm.isf(c/2)                    # two-sided critical value for threshold c
    return 1 - (norm.sf(z - ncp) + norm.cdf(-z - ncp))

fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True, facecolor=SURF)
for i, a in enumerate(alphas):
    for j, pw in enumerate(powers):
        ax = axes[i, j]; ax.set_facecolor(SURF)
        ncp = norm.isf(a/2) + norm.ppf(pw)      # effect size (in SE units) giving this power at this alpha
        ax.plot(c, c, color=C1, lw=2, label="Type I error")
        ax.plot(c, type2(c, ncp), color=C2, lw=2, label="Type II error")
        ax.axvline(a, color=INK2, lw=1, ls=(0, (3, 3)))
        b = 1 - pw
        for y, col in [(a, C1), (b, C2)]:
            ax.plot([a], [y], "o", ms=8, color=col, mec=SURF, mew=2, zorder=5)
        hi_is_II = b >= a
        ax.annotate(f"Type I = {a:.2f}", (a, a), xytext=(9, -14 if hi_is_II else 8), textcoords="offset points", color=INK, fontsize=9)
        ax.annotate(f"Type II = {b:.2f}", (a, b), xytext=(9, 8 if hi_is_II else -14), textcoords="offset points", color=INK, fontsize=9)
        ax.set_title(f"alpha = {a:.2f}, power = {int(pw*100)}%", color=INK, fontsize=11, loc="left")
        ax.set_xlim(0, 0.25); ax.set_ylim(0, 1)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=9)
        if j == 0: ax.set_ylabel("Error probability", color=INK2)
        if i == 2: ax.set_xlabel("p-value threshold (reject H0 if p ≤ threshold)", color=INK2, fontsize=9)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, labelcolor=INK, fontsize=11)
fig.suptitle("Type I and Type II error as the p-value threshold moves", x=0.01, ha="left", fontsize=15, color=INK, y=0.995)
fig.text(0.01, 0.955, "Two-sided z-test. In each panel the true effect is the one that gives the stated power at the stated alpha (dot and dashed line).",
         color=INK2, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("type1_type2_vs_pvalue.png", dpi=150, facecolor=SURF)
# check anchors
for a in alphas:
    for pw in powers:
        ncp = norm.isf(a/2)+norm.ppf(pw); print(a, pw, round(type2(np.array([a]), ncp)[0],4))
