"""Single entry point: rebuild every result and figure for the paper.

Run from this directory:
    python paper.py

Assumes the public CZ CELLxGENE atlases are downloaded to ~/fed_immune_tensor/data/ (see README "Data").
Outputs land in results/*.md and figures/*.pdf (both regenerable; not part of the deposit).

The three core atlases (lupus, COVID, IBD) drive recovery, privacy, DP-feasibility, the ablations, and the
cross-disease analysis. The "when does multicellularity matter" map additionally needs the per-tissue
atlases (lung, liver, kidney, heart); each is built and scanned only if its .h5ad is present, so the core
pipeline reproduces without them.
"""
import importlib
from core import config as C


def _run(modname, label=None):
    print(f"\n== {label or modname} ==", flush=True)
    importlib.import_module(modname).main()


def main():
    # 1. pseudobulk caches (core atlases)
    _run("core.build_pseudobulk", "build lupus pseudobulk cache")
    _run("core.build_covid", "build COVID pseudobulk cache")
    _run("core.build_ibd", "build IBD (gut) pseudobulk cache")

    # 2. centralized + federated recovery
    for m in ("centralized", "federated", "covid_analysis", "federated_incomplete_v2", "rigor"):
        _run(f"experiments.{m}")

    # 3. privacy: membership + attribute inference, leakage vs site size
    for m in ("privacy_attack", "extra_experiments"):
        _run(f"experiments.{m}")

    # 4. differential-privacy feasibility frontier
    for m in ("dp_frontier", "dp_frontier_sim"):
        _run(f"experiments.{m}")

    # 5. robustness: rank/site ablation, scalability, SVD-vs-CP
    for m in ("ablation", "scalability_cp"):
        _run(f"experiments.{m}")

    # 6. cross-disease federated meta-analysis
    _run("experiments.cross_disease")

    # 7. "when multicellularity matters" map (per-tissue atlases; skips any not downloaded)
    from core import build_generic
    from experiments import multicellular_gonogo, lung_federated
    for prefix, fname in [("kidney", "kidney.h5ad"), ("lung", "lung.h5ad"),
                          ("heart", "heart.h5ad"), ("liver", "liver.h5ad")]:
        if (C.DATA / fname).exists():
            print(f"\n== multicellularity map: {prefix} ==", flush=True)
            build_generic.main(prefix, fname)
            multicellular_gonogo.run(prefix)
        else:
            print(f"   (skip {prefix}: {fname} not in {C.DATA})")
    if (C.DATA / "lung.h5ad").exists():
        _run("experiments.lung_federated", "lung federated (the anchor fibrotic win)")

    # 8. manuscript figures
    _run("experiments.make_fig1")
    _run("experiments.make_figs")
    print("\nDONE -> results/ + figures/")


if __name__ == "__main__":
    main()
