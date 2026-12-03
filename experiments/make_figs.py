"""Result figures for the manuscript (Fig.2 recovery, Fig.3 DP frontier, Fig.4 privacy, Fig.5-7).
Values are the locked results in results/*.md."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
import sys
from core import config as C


def fig2(M):
    # ---------- Fig 2: federated recovery faithfulness ----------
    # Canvas is the manuscript text width (5.0 in) so the 7 pt text prints at 7 pt.
    regimes = ["IID $S$=4", "IID $S$=8", "ancestry", "cohort", "COVID (3 real sites)", "incomplete panel"]
    subcorr = [0.967, 0.974, 0.981, 0.980, 0.989, 1.000]
    fed_auc = [0.958, 0.957, 0.958, 0.956, 0.700, 0.958]
    cen_auc = [0.958, 0.958, 0.958, 0.958, 0.694, 0.958]
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 3.0))
    x = np.arange(len(regimes))
    ax[0].bar(x, subcorr, color="#2e86c1"); ax[0].set_ylim(0.9, 1.005)
    ax[0].set_ylabel("subspace corr.\nvs centralized", fontsize=8)
    ax[0].axhline(1.0, ls=":", c="grey", lw=0.8); ax[0].set_title("(a) program subspace recovery", fontsize=8)
    w = 0.38
    ax[1].bar(x - w/2, cen_auc, w, label="centralized", color="#b3b3b3")
    ax[1].bar(x + w/2, fed_auc, w, label="federated", color="#2e86c1")
    ax[1].set_ylim(0.5, 1.0)
    ax[1].set_ylabel("phenotype AUC", fontsize=8); ax[1].set_title("(b) phenotype separation", fontsize=8)
    # Legend above the panel title, outside the data area, so it covers no bar and no title.
    ax[1].legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=2, frameon=False,
                 handlelength=1.2, columnspacing=1.0)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(regimes, fontsize=7, rotation=40, ha="right", rotation_mode="anchor")
        a.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(M / "fig2_recovery.pdf", bbox_inches="tight"); plt.close(fig)
    print("wrote fig2_recovery.pdf")


def fig3_fig4(M):
    # ---------- Fig 3: DP-feasibility frontier (simulated, high-SNR) ----------
    ns = [200, 500, 1000, 2000, 5000]
    P1800 = {1: [.05,.05,.05,.05,.06], 4: [.05,.05,.05,.07,.54], "inf": [.98,.99,1.0,1.0,.95]}
    P7200 = {1: [.03,.03,.03,.03,.03], 4: [.03,.03,.03,.03,.03], "inf": [.91,.96,.98,.99,1.0]}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for a, (P, grid, ttl) in zip(ax, [(1800, P1800, "$P=1800$"), (7200, P7200, "$P=7200$")]):
        for eps, c in [("inf", "#1e8449"), (4, "#e67e22"), (1, "#c0392b")]:
            a.plot(ns, grid[eps], marker="o", color=c, label=f"$\\varepsilon=${'$\\infty$' if eps=='inf' else eps}")
        a.axhline(0.7, ls="--", c="grey", lw=0.9)
        a.axvspan(100, 640, color="#fdebd0", alpha=0.6)  # real-cohort range n=117-636
        a.text(330, 0.13, "real\ncohorts", fontsize=6, ha="center", color="#7b241c")
        a.set_xscale("log"); a.set_xlabel("donors $n$", fontsize=8); a.set_title(ttl, fontsize=8); a.legend(fontsize=7)
    ax[0].set_ylabel("subspace corr. (DP)", fontsize=8)
    fig.tight_layout(); fig.savefig(M / "fig3_dpfrontier.pdf", bbox_inches="tight"); plt.close(fig)

    # ---------- Fig 4: membership-inference by release object ----------
    labels = ["merged global\nsubspace", "incomplete-panel\nloadings (HE/MPC)", "site-specific\nsubspaces",
              "donor Gram\nrevealed", "per-donor\ncoordinates"]
    mia = [0.609, 0.609, 0.906, 1.000, 1.000]
    cols = ["#1e8449", "#1e8449", "#e67e22", "#c0392b", "#c0392b"]
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    ax.barh(range(len(labels))[::-1], mia, color=cols)
    ax.set_yticks(range(len(labels))[::-1]); ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(0.5, ls=":", c="grey", lw=0.9); ax.set_xlim(0.4, 1.03); ax.set_xlabel("membership-inference AUC", fontsize=8)
    ax.text(0.5, -0.6, "0.5 = no leakage", fontsize=6, color="grey")
    fig.tight_layout(); fig.savefig(M / "fig4_privacy.pdf", bbox_inches="tight"); plt.close(fig)
    print("wrote fig3_dpfrontier.pdf, fig4_privacy.pdf")


def fig5_fig6(M):
    # ---------- Fig 5: cross-disease federated meta-analysis ----------
    dis = ["lupus", "COVID", "IBD"]; auc_sh = [0.842, 0.576, 0.796]; corr_own = [0.592, 0.859, 0.784]
    # Canvas is the printed width (0.7 of the text width, 3.5 in) so the 7 pt text prints at 7 pt.
    fig, ax = plt.subplots(figsize=(3.5, 3.0)); xx = np.arange(3); w = 0.38
    ax.bar(xx - w/2, auc_sh, w, label="shared-program disease AUC", color="#2e86c1")
    ax.bar(xx + w/2, corr_own, w, label="corr. to disease-own program", color="#8e44ad")
    ax.set_xticks(xx); ax.set_xticklabels(dis, fontsize=8); ax.set_ylim(0, 1.0); ax.axhline(0.5, ls=":", c="grey", lw=0.8)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title("Shared IFN program (ISG enrich. 0.95)", fontsize=8)
    # Legend below the axes: inside, it covered the COVID bar.
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout(); fig.savefig(M / "fig5_crossdisease.pdf", bbox_inches="tight"); plt.close(fig)

    # ---------- Fig 6: per-site MIA vs site size (no secure aggregation) ----------
    ns = [20, 40, 65, 130]; mia_s = [0.976, 0.846, 0.713, 0.608]
    # Canvas is the printed width (0.7 of the text width, 3.5 in) so the 7 pt text prints at 7 pt.
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.plot(ns, mia_s, "o-", color="#c0392b"); ax.axhline(0.609, ls="--", c="#1e8449", lw=1.0, label="merged global subspace 0.61")
    ax.set_xlabel("donors per site $n_s$", fontsize=8); ax.set_ylabel("site-subspace MIA-AUC", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.set_title("Site-subspace leakage\nis worse for small sites", fontsize=8); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(M / "fig6_sitesize.pdf", bbox_inches="tight"); plt.close(fig)
    print("wrote fig5_crossdisease.pdf, fig6_sitesize.pdf")


def fig7(M):
    # ---------- Fig 7: scalability (runtime vs donors and sites) ----------
    # Canvas is the manuscript text width (5.0 in) so the 7 pt text prints at 7 pt.
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.4))
    ax[0].plot([50,100,200,261],[0.025,0.038,0.069,0.095],"o-",color="#16a085")
    ax[0].set_xlabel("donors $n$ (4 sites)",fontsize=8); ax[0].set_ylabel("federated runtime (s)",fontsize=8)
    ax[0].set_title("(a) runtime vs donors",fontsize=8)
    ax[0].set_xticks([50,100,150,200,250])
    ax[1].plot([2,4,8,16,32],[0.118,0.101,0.108,0.156,0.209],"o-",color="#16a085")
    ax[1].set_xlabel("number of sites $S$",fontsize=8); ax[1].set_title("(b) runtime vs sites",fontsize=8); ax[1].set_xscale("log")
    # Log axis: label only the plotted site counts and drop the minor-tick labels that collided.
    ax[1].set_xticks([2,4,8,16,32]); ax[1].set_xticklabels(["2","4","8","16","32"])
    ax[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for a in ax:
        a.tick_params(axis="both", labelsize=7)
    fig.tight_layout(); fig.savefig(M / "fig7_scalability.pdf", bbox_inches="tight"); plt.close(fig)
    print("wrote fig7_scalability.pdf")


FIGS = {"fig2": fig2, "fig3_fig4": fig3_fig4, "fig5_fig6": fig5_fig6, "fig7": fig7}


def main(names=None):
    """Regenerate the named figure groups (default: all); each is drawn from the literals above, no cache is read."""
    for n in (names or FIGS):
        FIGS[n](C.FIGURES)


if __name__ == "__main__":
    main(sys.argv[1:])
