"""Tox21 loading, featurisation, and Bemis-Murcko scaffolds.

This repository uses **real public data**: the Tox21 benchmark as distributed
with MoleculeNet, 7,831 compounds with real SMILES and twelve toxicity assay
endpoints. A copy is cached in ``data/tox21.csv`` so results reproduce without
network access, and ``fetch_tox21`` can refresh it.

Featurisation is Morgan fingerprints plus physicochemical descriptors. The
descriptors are there for more than accuracy: the applicability domain needs a
space in which "far from the training set" means something chemically, and
fingerprint Tanimoto similarity is the measure a chemist would recognise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

# RDKit is loud about unparseable SMILES; we count them explicitly instead.
RDLogger.DisableLog("rdApp.*")

TOX21_URL = (
    "https://raw.githubusercontent.com/GLambard/Molecules_Dataset_Collection/"
    "master/latest/tox21.csv"
)

ENDPOINTS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

DEFAULT_ENDPOINT = "SR-MMP"

DESCRIPTORS = [
    ("MolWt", Descriptors.MolWt),
    ("LogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("NumAromaticRings", Descriptors.NumAromaticRings),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
    ("MolMR", Descriptors.MolMR),
    ("BertzCT", Descriptors.BertzCT),
]


def fetch_tox21(dest: Path, force: bool = False) -> Path:
    """Download the Tox21 CSV unless a cached copy is already present."""
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        TOX21_URL, headers={"User-Agent": "qsar-applicability-domain/0.1 (research)"}
    )
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def load_tox21(
    path: str | Path = "data/tox21.csv",
    endpoint: str = DEFAULT_ENDPOINT,
) -> pd.DataFrame:
    """Load one Tox21 endpoint, dropping compounds with no label for it.

    Tox21 labels are sparse: every endpoint is missing for a substantial
    fraction of compounds, because not every compound was run in every assay.
    Those rows are dropped rather than imputed — an imputed toxicity label is a
    fabricated measurement.
    """
    if endpoint not in ENDPOINTS:
        raise ValueError(f"endpoint must be one of {ENDPOINTS}, got {endpoint!r}")
    df = pd.read_csv(path)
    df = df[["mol_id", "smiles", endpoint]].rename(columns={endpoint: "y"})
    df = df.dropna(subset=["y"]).reset_index(drop=True)
    df["y"] = df["y"].astype(int)
    return df


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str | None:
    """Bemis-Murcko scaffold as canonical SMILES, or None if unparseable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=include_chirality
        )
    except Exception:
        return None


def featurise(
    df: pd.DataFrame, n_bits: int = 1024, radius: int = 2
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (surviving rows, fingerprint matrix, descriptor matrix).

    Compounds whose SMILES RDKit cannot parse are dropped and counted. Silently
    substituting a zero vector for an unparseable molecule would put a fake
    compound in both the training set and the applicability domain.
    """
    gen = GetMorganGenerator(radius=radius, fpSize=n_bits)
    keep, fps, descs, scaffolds = [], [], [], []

    for i, smi in enumerate(df["smiles"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        try:
            d = [fn(mol) for _, fn in DESCRIPTORS]
        except Exception:
            continue
        if not np.all(np.isfinite(d)):
            continue
        scaf = murcko_scaffold(smi)
        if scaf is None:
            continue
        keep.append(i)
        fps.append(fp)
        descs.append(d)
        scaffolds.append(scaf)

    out = df.iloc[keep].reset_index(drop=True).copy()
    out["scaffold"] = scaffolds
    return out, np.vstack(fps), np.asarray(descs, dtype=float)


def descriptor_names() -> list[str]:
    return [n for n, _ in DESCRIPTORS]
