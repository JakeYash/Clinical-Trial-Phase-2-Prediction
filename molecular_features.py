"""Compute Morgan molecular fingerprints from SMILES for each trial.

Reads ``data/processed/trials_dataset.csv`` and converts each trial's
``smiless`` column to a 2048-bit Morgan fingerprint (radius=2) using RDKit.
Trials with missing or unparseable SMILES get a zero vector.

Output: ``data/processed/molecular_features.csv``
  - One row per trial (nct_id + 2048 fp_* columns).
  - Join onto the trial table in feature_engineering.py via --fingerprints.

Usage:
    python3 molecular_features.py
    python3 molecular_features.py --trials data/processed/trials_dataset.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import ast
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_TRIALS = ROOT_DIR / "data" / "processed" / "trials_dataset.csv"
DEFAULT_OUTPUT = ROOT_DIR / "data" / "processed" / "molecular_features.csv"

FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048
_MORGAN_GEN = GetMorganGenerator(radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS)


def _extract_first_smiles(smiles: str) -> str | None:
    """Extract the first SMILES string from various storage formats.

    The smiless column stores values as Python list strings, e.g.
    "['CC1=...', 'CC2=...']". Parse those with ast.literal_eval, then
    also handle plain strings and pipe-separated values as fallbacks.
    """
    value = smiles.strip()
    if value.startswith("["):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)) and parsed:
                return str(parsed[0]).strip()
        except (ValueError, SyntaxError):
            pass
        return None
    # Plain string or pipe-separated — take the first segment.
    return value.split("|")[0].strip() or None


def smiles_to_fingerprint(smiles: str | None) -> np.ndarray:
    """Return a 2048-bit Morgan fingerprint, or zeros on failure."""
    zero = np.zeros(FINGERPRINT_BITS, dtype=np.uint8)
    if not smiles or not isinstance(smiles, str) or smiles.strip().lower() in {"nan", "none", ""}:
        return zero
    first = _extract_first_smiles(smiles)
    if not first:
        return zero
    mol = Chem.MolFromSmiles(first)
    if mol is None:
        return zero
    fp = _MORGAN_GEN.GetFingerprint(mol)
    return np.frombuffer(fp.ToBitString().encode(), dtype=np.uint8) - ord("0")


def compute_fingerprints(trials_path: Path, output_path: Path) -> None:
    df = pd.read_csv(trials_path, low_memory=False, usecols=lambda c: c in {"nct_id", "smiless"})
    if "nct_id" not in df.columns:
        raise ValueError(f"{trials_path}: missing nct_id column")

    smiles_col = df.get("smiless", pd.Series([""] * len(df)))
    nct_ids = df["nct_id"].tolist()

    rows = []
    n_zero = 0
    for nct_id, smiles in tqdm(zip(nct_ids, smiles_col), total=len(nct_ids), desc="Morgan fingerprints"):
        fp = smiles_to_fingerprint(smiles)
        if fp.sum() == 0:
            n_zero += 1
        rows.append(fp)

    fp_array = np.stack(rows)
    col_names = [f"fp_{i}" for i in range(FINGERPRINT_BITS)]
    out = pd.DataFrame(fp_array, columns=col_names)
    out.insert(0, "nct_id", nct_ids)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    n_total = len(df)
    n_nonzero = n_total - n_zero
    print(f"Fingerprints computed: {n_nonzero}/{n_total} trials had parseable SMILES.")
    print(f"Zero vectors (missing/unparseable SMILES): {n_zero}/{n_total}")
    print(f"Output: {output_path}  ({n_total} rows x {FINGERPRINT_BITS + 1} columns)")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=DEFAULT_TRIALS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    compute_fingerprints(args.trials, args.output)
