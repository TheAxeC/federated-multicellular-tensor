"""Fig. 1 schematic for the manuscript: federated multicellular tensor decomposition.
Top row = complete-panel (subspace merge, private). Bottom = incomplete-panel (donor-gram coupling)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from core import config as C


def main():
    fig, ax = plt.subplots(figsize=(7.2, 4.3)); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 6)

    def box(x, y, w, h, text, fc="#eef3fb", ec="#33557a", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                     lw=1.2, color="#444"))

    # --- top: complete-panel ---
    ax.text(0.1, 5.7, "(a) Complete-panel federation (private subspace merge)", fontsize=9, weight="bold")
    for i, yy in enumerate([4.6, 3.5]):
        box(0.2, yy, 1.9, 0.8, f"Site {i+1}\n donor$\\times$celltype$\\times$gene\n(cells stay local)", fs=7)
        box(2.6, yy + 0.05, 1.7, 0.7, "local subspace\n$M_s=\\Sigma_s V_s^\\top$", fc="#fdf2e9", ec="#b9770e", fs=7)
        arrow(2.1, yy + 0.4, 2.6, yy + 0.4)
        arrow(4.3, yy + 0.4, 5.1, 4.45)
    ax.text(0.6, 3.35, "$\\vdots$", fontsize=12)
    box(5.1, 4.0, 1.9, 0.9, "secure\naggregation\n$+$ stacked SVD", fc="#eafaf1", ec="#1e8449", fs=7)
    box(7.4, 4.05, 2.3, 0.8, "global program\n$V_{\\mathrm{fed}}=V_{\\mathrm{central}}$\n(up to truncation)", fs=7)
    arrow(7.0, 4.45, 7.4, 4.45)
    ax.text(5.2, 3.75, "only program subspaces shared; cells stay local", fontsize=6.5, color="#555")

    # --- bottom: incomplete-panel ---
    ax.text(0.1, 2.7, "(b) Incomplete-panel federation (donor-mode coupling; vertical FL)", fontsize=9, weight="bold")
    box(0.2, 1.5, 2.1, 0.8, "Site 1: cell types $\\{1,2,3\\}$\n(shared donors)", fs=7)
    box(0.2, 0.5, 2.1, 0.8, "Site 2: cell types $\\{4,5\\}$\n(shared donors)", fs=7)
    box(2.8, 0.9, 1.9, 0.9, "donor-gram\n$G=\\sum_s G_s$", fc="#fdedec", ec="#b03a2e", fs=7)
    arrow(2.3, 1.9, 2.8, 1.5); arrow(2.3, 0.9, 2.8, 1.2)
    box(5.1, 0.95, 2.0, 0.8, "full program\n(all cell types)", fs=7)
    arrow(4.7, 1.35, 5.1, 1.35)
    ax.text(2.55, 0.42, "donors matched across sites; coupling under HE/MPC, only loadings released", fontsize=5.8, color="#555")

    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig1_schematic.pdf", bbox_inches="tight")
    print("wrote figures/fig1_schematic.pdf")


if __name__ == "__main__":
    main()
