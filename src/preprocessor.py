"""Preprocessing, DNA validation, bidirectional PAM scanning, and 4x20 tensor encoding.

Uses Biopython for sequence validation, reverse-complement strand mapping,
and nearest-neighbor melting temperature (Tm), plus NumPy for canonical
(4, 20) one-hot tensor construction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp as mt
from Bio.SeqUtils import gc_fraction

# Canonical channel ordering for 4 x 20 one-hot DNA encoding
NUCLEOTIDE_ORDER: Tuple[str, ...] = ("A", "C", "G", "T")
NUCLEOTIDE_TO_IDX: Dict[str, int] = {base: idx for idx, base in enumerate(NUCLEOTIDE_ORDER)}

# Sugimoto et al. (1995) RNA-DNA hybrid nearest-neighbor ΔG°_37 (kcal/mol)
# Keyed by 2-nt DNA target dinucleotide (5'->3' sense strand corresponding to RNA guide).
_RNA_DNA_NN_DG37: Dict[str, float] = {
    "AA": -1.0, "AT": -0.9, "AC": -2.1, "AG": -1.8,
    "TA": -0.6, "TT": -0.2, "TC": -1.5, "TG": -0.9,
    "CA": -0.9, "CT": -1.1, "CC": -2.1, "CG": -1.7,
    "GA": -1.3, "GT": -1.6, "GC": -2.7, "GG": -2.9,
}
_INITIATION_DG37: float = 3.1  # Duplex initiation penalty (kcal/mol)


@dataclass
class PAMSite:
    """Structured representation of a discovered SpCas9 NGG PAM site and 20-nt protospacer."""

    site_id: str
    seq_id: str
    protospacer_20nt: str
    pam_3nt: str
    target_23nt: str
    strand: str
    start_0idx: int
    end_0idx: int
    gc_percent: float
    tm_celsius: float
    delta_g_kcal_mol: float
    seed_gc_percent: float
    max_homopolymer: int
    self_complementarity: int


def normalize_sequence(raw_seq: str) -> str:
    """Strip whitespace/newlines and convert to uppercase."""
    return re.sub(r"\s+", "", str(raw_seq)).upper()


def validate_dna_sequence(raw_seq: str, min_length: int = 20) -> Tuple[bool, str, str]:
    """Validate that a DNA sequence contains only canonical A, C, G, T bases.

    Returns:
        (is_valid, cleaned_sequence, message)
    """
    cleaned = normalize_sequence(raw_seq)
    if not cleaned:
        return False, "", "Empty sequence provided."

    invalid_matches = [(m.start(), m.group()) for m in re.finditer(r"[^ACGT]", cleaned)]
    if invalid_matches:
        unique_bad = sorted({ch for _, ch in invalid_matches})
        sample_locs = ", ".join(f"{ch}@pos{pos + 1}" for pos, ch in invalid_matches[:5])
        return (
            False,
            cleaned,
            f"Invalid non-ACGT base(s) detected ({', '.join(unique_bad)}; e.g. {sample_locs}).",
        )

    if len(cleaned) < min_length:
        return (
            False,
            cleaned,
            f"Sequence length {len(cleaned)} nt is shorter than minimum {min_length} nt.",
        )

    return True, cleaned, f"Valid DNA sequence ({len(cleaned)} nt, canonical ACGT only)."


def max_homopolymer_run(seq: str) -> int:
    """Return length of the longest consecutive identical-base run (e.g. TTTT -> 4)."""
    if not seq:
        return 0
    best = 1
    current = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


def estimate_self_complementarity(seq: str, min_stem: int = 4) -> int:
    """Count internal reverse-complement k-mer matches (>= min_stem) indicating hairpin risk."""
    n = len(seq)
    if n < min_stem * 2:
        return 0
    rc_full = str(Seq(seq).reverse_complement())
    hits = 0
    for i in range(n - min_stem + 1):
        kmer = seq[i : i + min_stem]
        if kmer in rc_full:
            hits += 1
    return hits


def compute_rna_dna_delta_g(protospacer_20nt: str) -> float:
    """Estimate RNA-DNA R-loop duplex free energy ΔG°_37 (kcal/mol) via nearest-neighbor table."""
    seq = normalize_sequence(protospacer_20nt)
    if len(seq) < 2 or re.search(r"[^ACGT]", seq):
        return 0.0
    dg = _INITIATION_DG37
    for i in range(len(seq) - 1):
        dinuc = seq[i : i + 2]
        dg += _RNA_DNA_NN_DG37.get(dinuc, -1.3)
    return round(float(dg), 3)


def compute_biophysical_metrics(protospacer_20nt: str) -> Dict[str, float]:
    """Compute GC%, Biopython nearest-neighbor Tm (°C), ΔG°_37, seed GC%, homopolymer, hairpin proxy."""
    seq = normalize_sequence(protospacer_20nt)
    is_valid, seq, msg = validate_dna_sequence(seq, min_length=20)
    if not is_valid:
        raise ValueError(msg)

    bio_seq = Seq(seq)
    gc_pct = round(float(gc_fraction(bio_seq) * 100.0), 2)
    seed_seq = seq[10:20] if len(seq) >= 20 else seq[-10:]
    seed_gc_pct = round(float(gc_fraction(Seq(seed_seq)) * 100.0), 2)

    # Biopython Nearest-Neighbor Tm for RNA/DNA hybrid duplex (fallback to DNA_NN4 if needed)
    try:
        tm_val = float(
            mt.Tm_NN(
                bio_seq,
                nn_table=mt.R_DNA_NN1,
                Na=50.0,
                Mg=1.5,
                dnac1=250.0,
                dnac2=250.0,
            )
        )
    except Exception:
        tm_val = float(mt.Tm_NN(bio_seq, nn_table=mt.DNA_NN4))

    delta_g = compute_rna_dna_delta_g(seq)
    homo = max_homopolymer_run(seq)
    self_comp = estimate_self_complementarity(seq, min_stem=4)

    return {
        "gc_percent": gc_pct,
        "seed_gc_percent": seed_gc_pct,
        "tm_celsius": round(tm_val, 2),
        "delta_g_kcal_mol": delta_g,
        "max_homopolymer": int(homo),
        "self_complementarity": int(self_comp),
    }


def scan_pam_sites(
    sequence: str,
    seq_id: str = "Target_Locus",
    pam_motif: str = "NGG",
) -> List[PAMSite]:
    """Scan both forward (+) and reverse-complement (-) strands for 20-nt protospacer + NGG PAM.

    Coordinates are reported in 0-based forward-strand genomic indexing [start_0idx, end_0idx).
    """
    is_valid, cleaned, msg = validate_dna_sequence(sequence, min_length=23)
    if not is_valid:
        raise ValueError(f"[{seq_id}] {msg}")

    if pam_motif.upper() != "NGG":
        raise ValueError("Only SpCas9 NGG PAM motif is supported in this prototype.")

    n = len(cleaned)
    sites: List[PAMSite] = []
    counter = 0

    # Forward (+) strand: [20-nt protospacer][NGG]
    for m in re.finditer(r"(?=([ACGT]{20}[ACGT]GG))", cleaned):
        start = m.start()
        end = start + 23
        target_23 = m.group(1)
        proto = target_23[:20]
        pam = target_23[20:]
        metrics = compute_biophysical_metrics(proto)
        counter += 1
        sites.append(
            PAMSite(
                site_id=f"{seq_id}_PAM_{counter:03d}_FWD",
                seq_id=seq_id,
                protospacer_20nt=proto,
                pam_3nt=pam,
                target_23nt=target_23,
                strand="+",
                start_0idx=start,
                end_0idx=end,
                gc_percent=metrics["gc_percent"],
                tm_celsius=metrics["tm_celsius"],
                delta_g_kcal_mol=metrics["delta_g_kcal_mol"],
                seed_gc_percent=metrics["seed_gc_percent"],
                max_homopolymer=int(metrics["max_homopolymer"]),
                self_complementarity=int(metrics["self_complementarity"]),
            )
        )

    # Reverse-complement (-) strand: scan rc sequence and map indices back to forward strand
    rc_seq = str(Seq(cleaned).reverse_complement())
    for m in re.finditer(r"(?=([ACGT]{20}[ACGT]GG))", rc_seq):
        rc_start = m.start()
        rc_end = rc_start + 23
        fwd_start = n - rc_end
        fwd_end = n - rc_start
        target_23 = m.group(1)
        proto = target_23[:20]
        pam = target_23[20:]
        metrics = compute_biophysical_metrics(proto)
        counter += 1
        sites.append(
            PAMSite(
                site_id=f"{seq_id}_PAM_{counter:03d}_REV",
                seq_id=seq_id,
                protospacer_20nt=proto,
                pam_3nt=pam,
                target_23nt=target_23,
                strand="-",
                start_0idx=fwd_start,
                end_0idx=fwd_end,
                gc_percent=metrics["gc_percent"],
                tm_celsius=metrics["tm_celsius"],
                delta_g_kcal_mol=metrics["delta_g_kcal_mol"],
                seed_gc_percent=metrics["seed_gc_percent"],
                max_homopolymer=int(metrics["max_homopolymer"]),
                self_complementarity=int(metrics["self_complementarity"]),
            )
        )

    sites.sort(key=lambda s: (s.start_0idx, 0 if s.strand == "+" else 1))
    return sites


def one_hot_encode_4x20(protospacer_20nt: str) -> np.ndarray:
    """Convert a 20-nt DNA protospacer into a fixed (4, 20) float32 one-hot tensor.

    Channel rows correspond to ('A', 'C', 'G', 'T').
    """
    is_valid, cleaned, msg = validate_dna_sequence(protospacer_20nt, min_length=20)
    if not is_valid:
        raise ValueError(msg)
    if len(cleaned) != 20:
        raise ValueError(f"Expected exactly 20 nt protospacer, got {len(cleaned)} nt.")

    tensor = np.zeros((4, 20), dtype=np.float32)
    for col, base in enumerate(cleaned):
        tensor[NUCLEOTIDE_TO_IDX[base], col] = 1.0
    return tensor


def decode_one_hot_4x20(tensor: np.ndarray) -> str:
    """Decode a (4, 20) probability or one-hot tensor back into a 20-nt ACGT string."""
    arr = np.asarray(tensor)
    if arr.shape != (4, 20):
        raise ValueError(f"Expected shape (4, 20), got {arr.shape}.")
    indices = np.argmax(arr, axis=0)
    return "".join(NUCLEOTIDE_ORDER[int(idx)] for idx in indices)


def one_hot_to_dataframe(protospacer_20nt: str) -> pd.DataFrame:
    """Return a human-readable 4 x 20 DataFrame labeling rows (A/C/G/T) and columns (Pos 1..20)."""
    tensor = one_hot_encode_4x20(protospacer_20nt)
    col_labels = [f"P{i + 1}:{b}" for i, b in enumerate(protospacer_20nt.upper())]
    return pd.DataFrame(tensor.astype(int), index=list(NUCLEOTIDE_ORDER), columns=col_labels)

