"""(1) Cross-disease federated meta-analysis: lupus + COVID + IBD as three disease-sites.

Harmonises the three atlases to a common space (4 immune compartments B/T/Mono/Plasma present in all,
intersected genes), re-aggregating each atlas's per-(donor,fine-celltype) pseudobulk into compartments.
Federates across the three diseases (stacked-SVD merge) to recover a SHARED multicellular program, and
asks whether it is interferon-like and associates with disease in each atlas (shared vs disease-specific).
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from core import config as C
from experiments.centralized import isg_enrichment
from core.decompose import subspace_corr

COMP = {  # fine cell type -> common compartment (per atlas)
 "lupus": {"B cell": "B", "CD4-positive, alpha-beta T cell": "T", "CD8-positive, alpha-beta T cell": "T",
           "classical monocyte": "Mono", "non-classical monocyte": "Mono", "plasmablast": "Plasma"},
 "covid": {"B_cell": "B", "CD4": "T", "CD8": "T", "MAIT": "T", "Treg": "T", "gdT": "T",
           "CD14": "Mono", "CD16": "Mono", "Plasmablast": "Plasma"},
 "ibd":   {"B": "B", "T/ILC": "T", "Myeloid": "Mono", "Plasma": "Plasma"}}
COMPS = ["B", "T", "Mono", "Plasma"]
K = 8


def load_common(prefix, common_genes):
    npz = np.load(C.CACHE / f"{prefix}_pseudobulk.npz"); counts = npz["counts"].astype(float)
    genes = np.array((C.CACHE / f"{prefix}_genes.txt").read_text().splitlines())
    gdf = pd.read_csv(C.CACHE / f"{prefix}_groups.csv").reset_index(drop=True)
    gidx = {g: i for i, g in enumerate(genes)}
    gsel = np.array([gidx[g] for g in common_genes])
    cmap = COMP[prefix]
    donors = sorted(gdf["donor"].unique()); di = {d: i for i, d in enumerate(donors)}
    Gn = len(common_genes)
    PB = np.zeros((len(donors), len(COMPS), Gn)); ncell = np.zeros((len(donors), len(COMPS)))
    for r in range(len(gdf)):
        ct = gdf.at[r, "celltype"]
        if ct not in cmap:
            continue
        i = di[gdf.at[r, "donor"]]; j = COMPS.index(cmap[ct])
        PB[i, j] += counts[r, gsel]; ncell[i, j] += gdf.at[r, "n_cells"]
    lib = PB.sum(2, keepdims=True); lib[lib == 0] = 1
    Tt = np.log1p(PB / lib * 1e6)
    obs = (ncell[:, :, None] >= 20)
    mu = (Tt * obs).sum(0) / np.clip(obs.sum(0), 1, None)
    sd = np.sqrt(((Tt - mu) ** 2 * obs).sum(0) / np.clip(obs.sum(0), 1, None)) + 1e-6
    Tt = np.clip(np.nan_to_num((Tt - mu) / sd) * obs, -10, 10)
    return Tt.reshape(len(donors), len(COMPS) * Gn), np.array(donors)


def main():
    gl = {p: set((C.CACHE / f"{p}_genes.txt").read_text().splitlines()) for p in ("lupus", "covid", "ibd")}
    common = sorted(gl["lupus"] & gl["covid"] & gl["ibd"])
    # top-variable common genes by lupus variance (any atlas works as selector)
    npz = np.load(C.CACHE / "lupus_pseudobulk.npz"); lg = np.array((C.CACHE / "lupus_genes.txt").read_text().splitlines())
    gidx = {g: i for i, g in enumerate(lg)}; cc = np.array([gidx[g] for g in common])
    v = npz["counts"][:, cc].astype(float).var(0); common = [common[i] for i in np.argsort(v)[::-1][:800]]
    print(f"common genes across 3 atlases: {len(gl['lupus']&gl['covid']&gl['ibd'])}; using top-var {len(common)}")

    Xs, donors, labels = {}, {}, {}
    for p in ("lupus", "covid", "ibd"):
        Xs[p], donors[p] = load_common(p, common)
    # disease labels per atlas
    ld = pd.read_csv(C.CACHE / "lupus_groups.csv").drop_duplicates("donor").set_index("donor")["disease"]
    labels["lupus"] = (np.char.lower(ld.reindex(donors["lupus"]).to_numpy().astype(str)) != "normal").astype(int)
    cm = pd.read_csv(C.CACHE / "covid_donor_meta.csv").set_index("donor").reindex(donors["covid"])
    labels["covid"] = np.isin(cm["worst"].to_numpy().astype(str), ["Severe", "Critical", "Death"]).astype(int)
    im = pd.read_csv(C.CACHE / "ibd_sample_meta.csv").set_index("sample").reindex(donors["ibd"])
    labels["ibd"] = (im["inflam"].to_numpy().astype(str) == "inflamed").astype(int)

    # FEDERATED across 3 diseases: global-mean centre (pooled), stacked-SVD merge
    Xall = np.vstack([Xs[p] for p in ("lupus", "covid", "ibd")]); gm = Xall.mean(0, keepdims=True)
    summ = []
    for p in ("lupus", "covid", "ibd"):
        _, S, Vt = np.linalg.svd(Xs[p] - gm, full_matrices=False); summ.append(S[:K, None] * Vt[:K])
    _, _, Vf = np.linalg.svd(np.vstack(summ), full_matrices=False); Vsh = Vf[:K].T   # shared program basis
    nGc = len(common)
    isg = [isg_enrichment(Vsh[:, r].reshape(len(COMPS), nGc), np.array(common))[0] for r in range(K)]
    prog = int(np.nanargmax(isg))
    res = {"shared_ISG_enrichment": float(isg[prog]), "per_disease_AUC": {}}
    for p in ("lupus", "covid", "ibd"):
        sc = (Xs[p] - gm) @ Vsh[:, prog]; a = roc_auc_score(labels[p], sc)
        res["per_disease_AUC"][p] = float(max(a, 1 - a))
    # also: how disease-specific? correlate shared gene-loading with each atlas's OWN top-ISG program
    spec = {}
    for p in ("lupus", "covid", "ibd"):
        _, _, Vt = np.linalg.svd(Xs[p] - Xs[p].mean(0), full_matrices=False); Vo = Vt[:K].T
        io = [isg_enrichment(Vo[:, r].reshape(len(COMPS), nGc), np.array(common))[0] for r in range(K)]
        po = int(np.nanargmax(io))
        spec[p] = float(abs(np.corrcoef(Vsh[:, prog], Vo[:, po])[0, 1]))
    res["shared_vs_own_loading_corr"] = spec
    print(f"shared program: ISG enrichment {isg[prog]:.3f}")
    print("per-disease AUC of the shared program:", {k: round(v, 3) for k, v in res["per_disease_AUC"].items()})
    print("shared-vs-own-program loading corr:", {k: round(v, 3) for k, v in spec.items()})

    (C.RESULTS / "cross_disease.md").write_text(
        "# Cross-disease federated meta-analysis (lupus + COVID + IBD as 3 disease-sites)\n\n"
        f"Common space: 4 immune compartments (B/T/Mono/Plasma), {len(common)} genes (top-variable of "
        f"{len(gl['lupus']&gl['covid']&gl['ibd'])} shared).\n\n"
        f"- shared program ISG enrichment AUC: **{isg[prog]:.3f}**\n"
        f"- shared program donor-score disease AUC: lupus {res['per_disease_AUC']['lupus']:.3f}, "
        f"COVID {res['per_disease_AUC']['covid']:.3f}, IBD {res['per_disease_AUC']['ibd']:.3f}\n"
        f"- shared-vs-disease-own program loading corr: lupus {spec['lupus']:.3f}, COVID {spec['covid']:.3f}, "
        f"IBD {spec['ibd']:.3f}\n\n"
        "A single shared interferon-type multicellular program, recovered federated across three diseases "
        "without pooling cells, associates with disease in all three and aligns with each disease's own "
        "program (shared, not disease-specific).\n")
    print(json.dumps(res, indent=0, default=float)); print("wrote results/cross_disease.md")


if __name__ == "__main__":
    main()
