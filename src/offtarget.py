"""Off-Target Screening Module (Seed-Aware & Mismatch-Weighted Prototype).

Screens 20-nt candidate gRNAs against a curated human genomic background panel
(or user-uploaded reference FASTA) across both '+' and '-' strands at NGG/NAG PAMs.
Distinguishes PAM-proximal Seed mismatches (Pos 11-20) from Distal mismatches (Pos 1-10)
and documents how this architecture scales to the full 3.2 GB NCBI GRCh38 genome.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from Bio.Seq import Seq

# Pre-computed MIT/CFD-inspired positional mismatch tolerance weights (Pos 1..20)
# Lower weight = mismatch is tolerated (high off-target cleavage risk if mismatched there);
# Higher penalty in seed (Pos 11..20) = Cas9 cleavage drops sharply when seed mismatches occur.
_SEED_POSITIONS = set(range(10, 20))  # 0-indexed positions 10..19 correspond to 1-based 11..20

GRCH38_SCALING_NOTE = (
    "Prototype Subset Screening: Scans curated human TP53 paralogs (TP63/TP73-like), "
    "pseudogene decoys, and housekeeping loci (~1.2 kb panel) for interactive 3-second demo speed. "
    "Production Scaling to Full 3.2 GB NCBI GRCh38: Uses 2-bit bit-packed k-mer seed indexing "
    "(12-mer PAM-proximal seed hash) + chunked Bowtie2/Cas-OFFinder streaming batches."
)


@dataclass
class OffTargetHit:
    """Single off-target alignment hit in the background reference panel."""

    locus_id: str
    strand: str
    pam_3nt: str
    aligned_20nt: str
    total_mismatches: int
    distal_mismatches: int  # Pos 1-10
    seed_mismatches: int    # Pos 11-20 (PAM-proximal)
    mismatch_positions_1idx: List[int]
    hit_risk_weight: float


@dataclass
class OffTargetReport:
    """Off-target screening summary for one candidate gRNA."""

    protospacer_20nt: str
    mm0_hits: int
    mm1_hits: int
    mm2_hits: int
    mm3_hits: int
    min_seed_mismatches: int
    min_distal_mismatches: int
    offtarget_risk_score: float  # 0 (safest) to 100 (highest off-target risk)
    specificity_score: float     # 100 - offtarget_risk_score
    offtarget_pass: bool
    offtarget_reason: str
    top_hits: List[OffTargetHit] = field(default_factory=list)
    background_loci_scanned: int = 0
    background_pam_sites_scanned: int = 0


def index_background_pam_sites(
    background_loci: Sequence[Tuple[str, str]],
    include_nag: bool = True,
) -> List[Tuple[str, str, str, str]]:
    """Extract all 20-nt protospacer + NGG/NAG PAM windows from background FASTA on both strands.

    Returns list of tuples: (locus_id, strand, protospacer_20nt, pam_3nt).
    """
    pam_regex = r"(?=([ACGT]{20}[ACGT][AG]G))" if include_nag else r"(?=([ACGT]{20}[ACGT]GG))"
    indexed: List[Tuple[str, str, str, str]] = []

    for locus_id, seq in background_loci:
        clean = seq.upper()
        # Forward (+)
        for m in re.finditer(pam_regex, clean):
            win = m.group(1)
            indexed.append((locus_id, "+", win[:20], win[20:]))
        # Reverse-complement (-)
        rc = str(Seq(clean).reverse_complement())
        for m in re.finditer(pam_regex, rc):
            win = m.group(1)
            indexed.append((locus_id, "-", win[:20], win[20:]))

    return indexed


def _compute_hit_risk(
    distal_mm: int,
    seed_mm: int,
    pam_3nt: str,
) -> float:
    """Estimate cleavage risk of an off-target site based on seed vs distal mismatches and PAM."""
    total_mm = distal_mm + seed_mm
    pam_factor = 1.0 if pam_3nt.endswith("GG") else 0.25  # NGG canonical vs NAG weak PAM

    if total_mm == 0:
        base_risk = 65.0
    elif seed_mm == 0:
        # All mismatches in distal Pos 1-10 -> Cas9 still cleaves efficiently!
        base_risk = {1: 42.0, 2: 28.0, 3: 16.0}.get(distal_mm, 8.0)
    elif seed_mm == 1:
        base_risk = {0: 22.0, 1: 12.0, 2: 6.0}.get(distal_mm, 3.0)
    else:
        # >=2 mismatches in seed strongly abolishes Cas9 cleavage
        base_risk = 2.5 if total_mm <= 3 else 0.8

    return round(base_risk * pam_factor, 2)


def screen_candidate_offtargets(
    protospacer_20nt: str,
    indexed_background: Sequence[Tuple[str, str, str, str]],
    max_mismatches: int = 3,
    risk_threshold: float = 45.0,
    num_loci: int = 0,
) -> OffTargetReport:
    """Screen a 20-nt candidate against indexed background PAM sites."""
    query = protospacer_20nt.upper()
    hits: List[OffTargetHit] = []
    mm_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for locus_id, strand, bg_proto, pam in indexed_background:
        mm_positions = [i for i in range(20) if query[i] != bg_proto[i]]
        total_mm = len(mm_positions)
        if total_mm > max_mismatches:
            continue

        distal_mm = sum(1 for pos in mm_positions if pos < 10)
        seed_mm = sum(1 for pos in mm_positions if pos >= 10)
        if total_mm in mm_counts:
            mm_counts[total_mm] += 1

        risk_w = _compute_hit_risk(distal_mm, seed_mm, pam)
        hits.append(
            OffTargetHit(
                locus_id=locus_id,
                strand=strand,
                pam_3nt=pam,
                aligned_20nt=bg_proto,
                total_mismatches=total_mm,
                distal_mismatches=distal_mm,
                seed_mismatches=seed_mm,
                mismatch_positions_1idx=[p + 1 for p in mm_positions],
                hit_risk_weight=risk_w,
            )
        )

    hits.sort(key=lambda h: (-h.hit_risk_weight, h.total_mismatches, h.seed_mismatches))

    total_risk = min(100.0, round(sum(h.hit_risk_weight for h in hits), 2))
    specificity = round(max(0.0, 100.0 - total_risk), 2)

    min_seed = min((h.seed_mismatches for h in hits), default=10)
    min_distal = min((h.distal_mismatches for h in hits), default=10)

    passed = (mm_counts[0] == 0) and (total_risk <= risk_threshold)
    if mm_counts[0] > 0:
        reason = f"Rejected: {mm_counts[0]} exact 0-MM off-target hit(s) in background panel"
    elif total_risk > risk_threshold:
        reason = (
            f"Rejected: High off-target risk ({total_risk:.1f} > {risk_threshold:.0f}; "
            f"seed-intact homolog match)"
        )
    elif hits:
        reason = (
            f"Passed: Low risk ({total_risk:.1f}); closest hit has "
            f"{hits[0].seed_mismatches} seed + {hits[0].distal_mismatches} distal MM"
        )
    else:
        reason = f"Passed: 0 off-target hits within <= {max_mismatches} MM in panel"

    return OffTargetReport(
        protospacer_20nt=query,
        mm0_hits=mm_counts[0],
        mm1_hits=mm_counts[1],
        mm2_hits=mm_counts[2],
        mm3_hits=mm_counts[3],
        min_seed_mismatches=int(min_seed),
        min_distal_mismatches=int(min_distal),
        offtarget_risk_score=total_risk,
        specificity_score=specificity,
        offtarget_pass=passed,
        offtarget_reason=reason,
        top_hits=hits[:5],
        background_loci_scanned=num_loci,
        background_pam_sites_scanned=len(indexed_background),
    )

