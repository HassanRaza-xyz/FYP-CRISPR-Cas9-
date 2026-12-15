"""Dataset & Sequence Inspection Module.

Ingests FASTA, CSV, or raw DNA text inputs (with automatic fallback to curated
built-in human TP53 locus FASTA and TP53 gRNA CSV datasets), validates sequences,
computes dataset intelligence metrics, and generates the Raw-vs-Engineered
feature proof demonstrating how raw ATCG strings become biophysical and tensor features.
"""

from __future__ import annotations

import io
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio import SeqIO

from src.preprocessor import (
    NUCLEOTIDE_ORDER,
    PAMSite,
    compute_biophysical_metrics,
    normalize_sequence,
    one_hot_encode_4x20,
    one_hot_to_dataframe,
    scan_pam_sites,
    validate_dna_sequence,
)

# Fallback inline TP53 exon 5-7 snippet in case disk data files are absent
_INLINE_FALLBACK_FASTA = (
    ">TP53_hg38_chr17_7675035_7675156_Fallback\n"
    "CCAGCTGCTCACCATCGCTATCTGAGCAGCGCTCATGGTGGGGGCAGCGCCTCACAACCTCCGTCATGTG\n"
    "CTGTGACTGCTTGTAGATGGCCATGGCGCGGACGCGGGTGCCGGGCGGGG\n"
)

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_FASTA_PATH = os.path.join(_DATA_DIR, "tp53_target_locus.fasta")
DEFAULT_CSV_PATH = os.path.join(_DATA_DIR, "tp53_grna_dataset.csv")
DEFAULT_BACKGROUND_FASTA_PATH = os.path.join(_DATA_DIR, "human_background_panel.fasta")


@dataclass
class SequenceRecordSummary:
    """Validation and composition summary for one input sequence or CSV row."""

    record_id: str
    raw_sequence: str
    length: int
    is_valid: bool
    validation_message: str
    gc_percent: float
    pam_hits_count: int
    strand_info: str = "Both (+/-)"
    measured_efficiency: Optional[float] = None


@dataclass
class DatasetInspectionReport:
    """Comprehensive dataset & sequence intelligence summary."""

    source_name: str
    input_mode: str  # "FASTA", "CSV", or "RAW_TEXT"
    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_records: int
    length_stats: Dict[str, float]
    nucleotide_counts: Dict[str, int]
    nucleotide_percentages: Dict[str, float]
    gc_distribution: List[float]
    records_table: pd.DataFrame
    valid_sequences: List[Tuple[str, str]]  # (record_id, cleaned_seq)
    discovered_pam_sites: List[PAMSite] = field(default_factory=list)
    csv_metadata_df: Optional[pd.DataFrame] = None
    raw_vs_engineered_example: Optional[Dict[str, Any]] = None


def _detect_sequence_column(df: pd.DataFrame) -> str:
    """Identify the DNA sequence column from common gRNA dataset schemas."""
    preferred = [
        "target_sequence_23nt",
        "protospacer_20nt",
        "target_sequence",
        "grna",
        "sgrna",
        "sequence",
        "seq",
        "guide",
        "spacer",
    ]
    lower_map = {col.lower().strip(): col for col in df.columns}
    for cand in preferred:
        if cand in lower_map:
            return lower_map[cand]
    for col in df.columns:
        sample_vals = df[col].dropna().astype(str).head(10).tolist()
        if sample_vals and all(len(normalize_sequence(v)) >= 20 and set(normalize_sequence(v)) <= set("ACGTN") for v in sample_vals):
            return col
    raise ValueError(
        f"Could not detect a DNA sequence column in CSV. Available columns: {list(df.columns)}"
    )


def _detect_efficiency_column(df: pd.DataFrame) -> Optional[str]:
    """Identify an optional measured knockout efficiency / score column."""
    preferred = ["measured_efficiency", "efficiency", "ko_efficiency", "score", "activity", "y"]
    lower_map = {col.lower().strip(): col for col in df.columns}
    for cand in preferred:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _build_raw_vs_engineered_proof(
    valid_sequences: List[Tuple[str, str]],
    pam_sites: List[PAMSite],
    input_mode: str,
) -> Optional[Dict[str, Any]]:
    """Construct a side-by-side comparison proving raw ATCG text becomes tensors and physics."""
    if not valid_sequences:
        return None

    first_id, first_seq = valid_sequences[0]
    raw_snippet = first_seq[:120] + ("..." if len(first_seq) > 120 else "")

    if pam_sites:
        site = pam_sites[0]
        proto = site.protospacer_20nt
        pam = site.pam_3nt
        coords = f"[{site.start_0idx}..{site.end_0idx}) on {site.seq_id}"
        strand = site.strand
        metrics = {
            "gc_percent": site.gc_percent,
            "seed_gc_percent": site.seed_gc_percent,
            "tm_celsius": site.tm_celsius,
            "delta_g_kcal_mol": site.delta_g_kcal_mol,
            "max_homopolymer": site.max_homopolymer,
            "self_complementarity": site.self_complementarity,
        }
    else:
        proto = first_seq[:20]
        pam = first_seq[20:23] if len(first_seq) >= 23 else "NGG (Implicit)"
        coords = f"[0..{min(len(first_seq), 23)}) on {first_id}"
        strand = "+"
        metrics = compute_biophysical_metrics(proto)

    tensor_4x20 = one_hot_encode_4x20(proto)
    tensor_df = one_hot_to_dataframe(proto)

    return {
        "input_mode": input_mode,
        "record_id": first_id,
        "raw_text_view": raw_snippet,
        "raw_char_count": len(first_seq),
        "protospacer_20nt": proto,
        "pam_3nt": pam,
        "coordinates": coords,
        "strand": strand,
        "total_pam_hits_in_dataset": len(pam_sites),
        "biophysical_metrics": metrics,
        "tensor_shape": list(tensor_4x20.shape),
        "tensor_4x20": tensor_4x20,
        "tensor_df": tensor_df,
    }


def _compute_dataset_report(
    records: List[Tuple[str, str, Optional[float], Optional[str]]],
    source_name: str,
    input_mode: str,
    csv_df: Optional[pd.DataFrame] = None,
) -> DatasetInspectionReport:
    """Compute validation stats, nucleotide composition, PAM sites, and Raw-vs-Feature proof."""
    base_counter: Counter = Counter()
    seen_seqs: set = set()
    duplicates = 0
    lengths: List[int] = []
    gc_dist: List[float] = []
    valid_seqs: List[Tuple[str, str]] = []
    all_pam_sites: List[PAMSite] = []
    summary_rows: List[Dict[str, Any]] = []

    for rec_id, raw_seq, eff_val, explicit_strand in records:
        cleaned = normalize_sequence(raw_seq)
        lengths.append(len(cleaned))
        for ch in cleaned:
            base_counter[ch if ch in NUCLEOTIDE_ORDER else "Other/N"] += 1

        is_dup = cleaned in seen_seqs and len(cleaned) > 0
        if is_dup:
            duplicates += 1
        seen_seqs.add(cleaned)

        is_valid, norm_seq, val_msg = validate_dna_sequence(cleaned, min_length=20)
        gc_pct = 0.0
        pam_hits: List[PAMSite] = []

        if is_valid:
            gc_pct = round(100.0 * (norm_seq.count("G") + norm_seq.count("C")) / len(norm_seq), 2)
            gc_dist.append(gc_pct)
            valid_seqs.append((rec_id, norm_seq))

            if len(norm_seq) >= 23:
                if input_mode == "CSV" and len(norm_seq) == 23 and norm_seq[21:23] == "GG":
                    # Direct 23-nt sgRNA+PAM row from CSV dataset
                    proto = norm_seq[:20]
                    pam = norm_seq[20:23]
                    m = compute_biophysical_metrics(proto)
                    pam_hits = [
                        PAMSite(
                            site_id=f"{rec_id}_SITE",
                            seq_id=rec_id,
                            protospacer_20nt=proto,
                            pam_3nt=pam,
                            target_23nt=norm_seq,
                            strand=explicit_strand or "+",
                            start_0idx=0,
                            end_0idx=23,
                            gc_percent=m["gc_percent"],
                            tm_celsius=m["tm_celsius"],
                            delta_g_kcal_mol=m["delta_g_kcal_mol"],
                            seed_gc_percent=m["seed_gc_percent"],
                            max_homopolymer=int(m["max_homopolymer"]),
                            self_complementarity=int(m["self_complementarity"]),
                        )
                    ]
                else:
                    pam_hits = scan_pam_sites(norm_seq, seq_id=rec_id)
            elif len(norm_seq) == 20:
                # 20-nt protospacer-only row (attach canonical NGG display PAM proxy)
                m = compute_biophysical_metrics(norm_seq)
                pam_hits = [
                    PAMSite(
                        site_id=f"{rec_id}_SPACER",
                        seq_id=rec_id,
                        protospacer_20nt=norm_seq,
                        pam_3nt="AGG",
                        target_23nt=norm_seq + "AGG",
                        strand=explicit_strand or "+",
                        start_0idx=0,
                        end_0idx=20,
                        gc_percent=m["gc_percent"],
                        tm_celsius=m["tm_celsius"],
                        delta_g_kcal_mol=m["delta_g_kcal_mol"],
                        seed_gc_percent=m["seed_gc_percent"],
                        max_homopolymer=int(m["max_homopolymer"]),
                        self_complementarity=int(m["self_complementarity"]),
                    )
                ]
            all_pam_sites.extend(pam_hits)

        summary_rows.append(
            {
                "Record ID": rec_id,
                "Length (nt)": len(cleaned),
                "Valid DNA": "Valid" if is_valid else "Invalid",
                "Duplicate": "Yes" if is_dup else "No",
                "GC (%)": gc_pct,
                "PAM Sites": len(pam_hits),
                "Measured Efficiency": eff_val,
                "Validation Note": val_msg,
            }
        )

    total_bases = max(1, sum(base_counter.values()))
    counts_dict = {b: int(base_counter.get(b, 0)) for b in (*NUCLEOTIDE_ORDER, "Other/N")}
    pct_dict = {b: round(100.0 * counts_dict[b] / total_bases, 2) for b in counts_dict}

    valid_count = len(valid_seqs)
    invalid_count = len(records) - valid_count
    length_arr = np.array(lengths, dtype=float) if lengths else np.array([0.0])

    length_stats = {
        "min": float(np.min(length_arr)),
        "mean": round(float(np.mean(length_arr)), 2),
        "median": float(np.median(length_arr)),
        "max": float(np.max(length_arr)),
        "total_bp": int(np.sum(length_arr)),
    }

    records_df = pd.DataFrame(summary_rows)
    proof = _build_raw_vs_engineered_proof(valid_seqs, all_pam_sites, input_mode)

    return DatasetInspectionReport(
        source_name=source_name,
        input_mode=input_mode,
        total_records=len(records),
        valid_records=valid_count,
        invalid_records=invalid_count,
        duplicate_records=duplicates,
        length_stats=length_stats,
        nucleotide_counts=counts_dict,
        nucleotide_percentages=pct_dict,
        gc_distribution=gc_dist,
        records_table=records_df,
        valid_sequences=valid_seqs,
        discovered_pam_sites=all_pam_sites,
        csv_metadata_df=csv_df,
        raw_vs_engineered_example=proof,
    )


def inspect_fasta_text(fasta_text: str, source_name: str = "Uploaded FASTA") -> DatasetInspectionReport:
    """Parse FASTA-formatted text (or fallback raw DNA string) and return DatasetInspectionReport."""
    stripped = fasta_text.strip()
    if not stripped:
        raise ValueError("Empty FASTA/sequence input.")

    # If user pasted raw DNA without '>' header, wrap it cleanly as a FASTA record
    if not stripped.startswith(">"):
        stripped = f">User_Target_Sequence\n{stripped}"

    records: List[Tuple[str, str, Optional[float], Optional[str]]] = []
    for idx, rec in enumerate(SeqIO.parse(io.StringIO(stripped), "fasta"), 1):
        rec_id = rec.id or f"Seq_{idx}"
        records.append((rec_id, str(rec.seq), None, None))

    if not records:
        raise ValueError("No FASTA records could be parsed from the input.")

    return _compute_dataset_report(records, source_name=source_name, input_mode="FASTA")


def inspect_csv_bytes(file_bytes: bytes, source_name: str = "Uploaded CSV") -> DatasetInspectionReport:
    """Parse an uploaded or built-in gRNA CSV dataset and return DatasetInspectionReport."""
    df = pd.read_csv(io.BytesIO(file_bytes))
    if df.empty:
        raise ValueError("Uploaded CSV file is empty.")

    seq_col = _detect_sequence_column(df)
    eff_col = _detect_efficiency_column(df)
    strand_col = next((c for c in df.columns if c.lower().strip() == "strand"), None)
    id_col = next(
        (c for c in df.columns if c.lower().strip() in {"rank", "id", "guide_id", "genomic_location"}),
        None,
    )

    records: List[Tuple[str, str, Optional[float], Optional[str]]] = []
    for idx, row in df.iterrows():
        raw_seq = "" if pd.isna(row[seq_col]) else str(row[seq_col])
        rec_id = f"Guide_{row[id_col]}" if id_col and not pd.isna(row[id_col]) else f"Row_{idx + 1}"
        eff_val = None
        if eff_col and not pd.isna(row[eff_col]):
            try:
                eff_val = float(row[eff_col])
            except (TypeError, ValueError):
                eff_val = None
        strand_val = str(row[strand_col]).strip() if strand_col and not pd.isna(row[strand_col]) else None
        records.append((rec_id, raw_seq, eff_val, strand_val))

    return _compute_dataset_report(records, source_name=source_name, input_mode="CSV", csv_df=df)


def load_builtin_tp53_fasta() -> DatasetInspectionReport:
    """Load built-in human TP53 target locus FASTA (chr17 exon blocks), with inline fallback."""
    if os.path.exists(DEFAULT_FASTA_PATH):
        with open(DEFAULT_FASTA_PATH, "r", encoding="utf-8") as f:
            return inspect_fasta_text(f.read(), source_name="Built-in TP53 Exon Locus (hg38 chr17)")
    return inspect_fasta_text(_INLINE_FALLBACK_FASTA, source_name="Inline TP53 Fallback Locus")


def load_builtin_tp53_csv() -> DatasetInspectionReport:
    """Load built-in TP53 gRNA screening CSV (105 real human TP53 target sites)."""
    if os.path.exists(DEFAULT_CSV_PATH):
        with open(DEFAULT_CSV_PATH, "rb") as f:
            return inspect_csv_bytes(f.read(), source_name="Built-in TP53 gRNA Dataset (105 sites)")
    return load_builtin_tp53_fasta()


def load_background_loci(custom_fasta_text: Optional[str] = None) -> List[Tuple[str, str]]:
    """Load background reference sequences for prototype off-target screening."""
    text = custom_fasta_text
    if not text and os.path.exists(DEFAULT_BACKGROUND_FASTA_PATH):
        with open(DEFAULT_BACKGROUND_FASTA_PATH, "r", encoding="utf-8") as f:
            text = f.read()
    if not text:
        return [("Fallback_GAPDH", "ATGGGGAAGGTGAAGGTCGGAGTCAACGGATTTGGTCGTATTGGGCGCCTGGTCACCAGGGCTGCTTTTAACTCTGGTAAAGTGG")]

    loci: List[Tuple[str, str]] = []
    for rec in SeqIO.parse(io.StringIO(text), "fasta"):
        is_valid, cleaned, _ = validate_dna_sequence(str(rec.seq), min_length=23)
        if is_valid:
            loci.append((rec.id, cleaned))
    return loci

