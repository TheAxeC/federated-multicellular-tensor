"""Paths + gene sets for the federated multicellular tensor go/no-go on the Perez 2022 lupus atlas.

Ground-truth biology (scITD, Nat Biotech 2024; Perez 2022 Science): the dominant axis of
inter-individual variation in lupus PBMCs is a coordinated INTERFERON-STIMULATED-GENE (ISG)
program, strongest in monocytes, that separates SLE from controls. A federated decomposition is
correct iff it recovers THAT program (and the SLE/control donor separation) as well as a central one.
"""
from pathlib import Path

ROOT = Path.home() / "fed_immune_tensor"
DATA = ROOT / "data"
CACHE = ROOT / "cache"
H5AD = DATA / "lupus.h5ad"

CODE = Path(__file__).resolve().parents[1]          # the package root (core/ lives one level down)
RESULTS = CODE / "results"                          # generated logs (regenerable; deposit-excluded)
FIGURES = CODE / "figures"                          # generated figure PDFs (regenerable; deposit-excluded)
for _p in (CACHE, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Type-I interferon-stimulated genes - the canonical lupus multicellular program (face-validation set).
ISG = ["ISG15", "IFI6", "IFI27", "IFI44", "IFI44L", "IFIT1", "IFIT3", "IFITM3", "MX1", "MX2",
       "OAS1", "OAS2", "OAS3", "OASL", "RSAD2", "STAT1", "STAT2", "IRF7", "XAF1", "LY6E",
       "USP18", "HERC5", "SIGLEC1", "EPSTI1", "PLSCR1", "SPATS2L"]
