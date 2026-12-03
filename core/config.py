"""Paths + gene sets for the federated multicellular tensor go/no-go on the Perez 2022 lupus atlas.

Ground-truth biology (scITD, Nat Biotech 2024; Perez 2022 Science): the dominant axis of
inter-individual variation in lupus PBMCs is a coordinated INTERFERON-STIMULATED-GENE (ISG)
program, strongest in monocytes, that separates SLE from controls. A federated decomposition is
correct iff it recovers THAT program (and the SLE/control donor separation) as well as a central one.
"""
import os
from pathlib import Path

# All local data lives under ~/data/<dataset>. Each CELLxGENE atlas sits in the folder named by its
# key in the hub's dataset registry (.oculus/data/research/data.yml) under FED_IMMUNE_DATA (default
# ~/data); the pseudobulk caches built from them sit under FED_IMMUNE_ROOT (default
# ~/data/fed-immune-tensor). Never hardcode an absolute /Users/... path here.
DATA_ROOT = Path(os.environ.get("FED_IMMUNE_DATA", Path.home() / "data"))
ROOT = Path(os.environ.get("FED_IMMUNE_ROOT", Path.home() / "data" / "fed-immune-tensor"))
CACHE = ROOT / "cache"

# The registry key of each atlas file, which names the folder the file sits in.
H5AD_KEYS = {
    "lupus.h5ad": "cellxgene-lupus",
    "covid.h5ad": "cellxgene-covid",
    "ibd.h5ad": "cellxgene-ibdverse",
    "lung.h5ad": "cellxgene-lung-ild",
    "liver.h5ad": "cellxgene-liver-psc",
    "heart.h5ad": "cellxgene-heart-dcm",
    "kidney.h5ad": "cellxgene-kidney",
    "ifald.h5ad": "cellxgene-ifald-liver",
    "cf.h5ad": "cellxgene-cf-airway",
}


def h5ad(fname):
    """The path of one atlas file, in the folder of its registry key."""
    return DATA_ROOT / H5AD_KEYS[fname] / fname


H5AD = h5ad("lupus.h5ad")

CODE = Path(__file__).resolve().parents[1]          # the package root (core/ lives one level down)
RESULTS = CODE / "results"                          # generated logs (regenerable; deposit-excluded)
FIGURES = CODE / "figures"                          # generated figure PDFs (regenerable; deposit-excluded)
for _p in (CACHE, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Type-I interferon-stimulated genes - the canonical lupus multicellular program (face-validation set).
ISG = ["ISG15", "IFI6", "IFI27", "IFI44", "IFI44L", "IFIT1", "IFIT3", "IFITM3", "MX1", "MX2",
       "OAS1", "OAS2", "OAS3", "OASL", "RSAD2", "STAT1", "STAT2", "IRF7", "XAF1", "LY6E",
       "USP18", "HERC5", "SIGLEC1", "EPSTI1", "PLSCR1", "SPATS2L"]
