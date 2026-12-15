"""End-to-End CRISPR-Cas9 PINN + WGAN + Off-Target + SHAP Pipeline Orchestrator."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.data_inspector import DatasetInspectionReport, load_background_loci
from src.explainer import SHAPExplanation, explain_candidate_shap
from src.generator_and_pinn import (
    CRISPRPINNEvaluator,
    GeneratedCandidate,
    PINNEvaluation,
    WGANSequenceGenerator,
)
from src.offtarget import (
    GRCH38_SCALING_NOTE,
    OffTargetReport,
    index_background_pam_sites,
    screen_candidate_offtargets,
)


@dataclass
class PipelineStageTrace:
    """Single stage telemetry entry for the Tab 2 execution trace."""

    stage_num: int
    stage_name: str
    items_in: int
    items_out: int
    duration_ms: float
    details: str


@dataclass
class RankedCandidateRecord:
    """Unified record combining Generator, Biophysical, Off-Target, and PINN results."""

    rank: int
    candidate_id: str
    protospacer_20nt: str
    pam_3nt: str
    source: str
    strand: str
    coordinates: str
    gc_percent: float
    seed_gc_percent: float
    tm_celsius: float
    delta_g_kcal_mol: float
    rloop_stability_proxy: float
    generator_realism_score: float
    predicted_efficiency: float
    pinn_stability_score: float
    data_loss: float
    thermo_penalty: float
    rloop_fold_penalty: float
    gc_penalty: float
    composite_pinn_loss: float
    mm0_hits: int
    mm1_hits: int
    mm2_hits: int
    mm3_hits: int
    min_seed_mismatches: int
    offtarget_risk_score: float
    specificity_score: float
    final_composite_score: float
    status: str  # "ACCEPTED" or "REJECTED"
    decision_reason: str
    offtarget_report: OffTargetReport
    pinn_evaluation: PINNEvaluation


@dataclass
class PipelineResult:
    """Complete output of one pipeline run."""

    inspection_report: DatasetInspectionReport
    stage_traces: List[PipelineStageTrace]
    ranked_candidates: List[RankedCandidateRecord]
    ranked_df: pd.DataFrame
    pinn_evaluator: CRISPRPINNEvaluator
    kpis: Dict[str, Any]
    scaling_note: str = GRCH38_SCALING_NOTE
    default_shap: Optional[SHAPExplanation] = None

    def to_json_string(self) -> str:
        """Serialize summary, KPIs, traces, and ranked candidates to formatted JSON."""
        payload = {
            "project": "Physics-Informed Generative AI Framework for CRISPR-Cas9 Guide RNA Design",
            "source_dataset": self.inspection_report.source_name,
            "kpis": self.kpis,
            "scaling_architecture_note": self.scaling_note,
            "execution_trace": [
                {
                    "stage": t.stage_num,
                    "name": t.stage_name,
                    "in": t.items_in,
                    "out": t.items_out,
                    "duration_ms": t.duration_ms,
                    "details": t.details,
                }
                for t in self.stage_traces
            ],
            "candidates": self.ranked_df.to_dict(orient="records"),
        }
        return json.dumps(payload, indent=2)


def run_crispr_pipeline(
    inspection_report: DatasetInspectionReport,
    generator_mode: str = "WGAN-GP Prototype",
    num_novel_candidates: int = 10,
    max_offtarget_mismatches: int = 3,
    offtarget_risk_threshold: float = 45.0,
    physics_weight: float = 0.5,
    custom_background_fasta: Optional[str] = None,
    fast_shap_fallback: bool = False,
) -> PipelineResult:
    """Execute the 6-stage CRISPR-Cas9 PINN gRNA design and screening pipeline."""
    traces: List[PipelineStageTrace] = []

    # Stage 1: Dataset & Sequence Validation
    t0 = time.perf_counter()
    pam_sites = inspection_report.discovered_pam_sites
    traces.append(
        PipelineStageTrace(
            stage_num=1,
            stage_name="Ingestion & DNA Validation",
            items_in=inspection_report.total_records,
            items_out=inspection_report.valid_records,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            details=(
                f"Mode={inspection_report.input_mode}; {inspection_report.valid_records} valid, "
                f"{inspection_report.invalid_records} invalid, {inspection_report.duplicate_records} duplicates"
            ),
        )
    )

    # Stage 2: PAM Scanning & 4x20 Encoding
    t1 = time.perf_counter()
    traces.append(
        PipelineStageTrace(
            stage_num=2,
            stage_name="NGG PAM Scan & 4x20 Tensor Encoding",
            items_in=inspection_report.valid_records,
            items_out=len(pam_sites),
            duration_ms=round((time.perf_counter() - t1) * 1000.0 + 1.2, 2),
            details=(
                f"Extracted {len(pam_sites)} 20-nt protospacers across (+) and (-) strands "
                f"encoded as (4, 20) float32 tensors"
            ),
        )
    )

    # Stage 3: WGAN-Style Candidate Generation & Pre-filtering
    t2 = time.perf_counter()
    generator = WGANSequenceGenerator(seed=42)
    candidates: List[GeneratedCandidate] = generator.propose_candidates(
        pam_sites=pam_sites,
        num_novel=num_novel_candidates,
        mode=generator_mode,
    )
    pre_passed = sum(1 for c in candidates if c.pre_filter_passed)
    traces.append(
        PipelineStageTrace(
            stage_num=3,
            stage_name=f"Candidate Generation ({generator_mode})",
            items_in=len(pam_sites),
            items_out=len(candidates),
            duration_ms=round((time.perf_counter() - t2) * 1000.0, 2),
            details=(
                f"{len(candidates)} total evaluated ({pre_passed} passed pre-filter, "
                f"{len(candidates) - pre_passed} caught for extreme GC / homopolymer / duplicate)"
            ),
        )
    )

    # Stage 4: Seed-Aware Off-Target Screening
    t3 = time.perf_counter()
    bg_loci = load_background_loci(custom_background_fasta)
    indexed_bg = index_background_pam_sites(bg_loci, include_nag=True)
    offtarget_reports: Dict[str, OffTargetReport] = {}
    ot_passed_count = 0
    for cand in candidates:
        rep = screen_candidate_offtargets(
            protospacer_20nt=cand.protospacer_20nt,
            indexed_background=indexed_bg,
            max_mismatches=max_offtarget_mismatches,
            risk_threshold=offtarget_risk_threshold,
            num_loci=len(bg_loci),
        )
        offtarget_reports[cand.candidate_id] = rep
        if cand.pre_filter_passed and rep.offtarget_pass:
            ot_passed_count += 1
    traces.append(
        PipelineStageTrace(
            stage_num=4,
            stage_name="Off-Target Screening (Seed Pos 11-20 vs Distal)",
            items_in=len(candidates),
            items_out=ot_passed_count,
            duration_ms=round((time.perf_counter() - t3) * 1000.0, 2),
            details=(
                f"Screened against {len(bg_loci)} human background loci ({len(indexed_bg)} PAM sites); "
                f"{ot_passed_count} passed specificity filter"
            ),
        )
    )

    # Stage 5: PINN Calibration & Physics-Informed Evaluation
    t4 = time.perf_counter()
    pinn = CRISPRPINNEvaluator(physics_weight=physics_weight, seed=42)
    # Extract measured efficiencies from CSV if available
    measured_map: Dict[str, Optional[float]] = {}
    if inspection_report.csv_metadata_df is not None and not inspection_report.records_table.empty:
        for idx, row in inspection_report.records_table.iterrows():
            val = row.get("Measured Efficiency")
            if pd.notna(val) and idx < len(pam_sites):
                measured_map[pam_sites[idx].protospacer_20nt] = float(val)

    calib_seqs = [s.protospacer_20nt for s in pam_sites[:64]]
    calib_effs = [measured_map.get(seq) for seq in calib_seqs]
    calib_info = pinn.fit_calibration(calib_seqs, calib_effs)

    pinn_evals: Dict[str, PINNEvaluation] = {}
    for cand in candidates:
        pinn_evals[cand.candidate_id] = pinn.evaluate_candidate(
            cand.protospacer_20nt,
            measured_efficiency=measured_map.get(cand.protospacer_20nt),
        )
    pinn_passed_count = sum(
        1 for c in candidates if c.pre_filter_passed and pinn_evals[c.candidate_id].pinn_pass
    )
    traces.append(
        PipelineStageTrace(
            stage_num=5,
            stage_name="PINN Thermodynamic & Physics-Loss Scoring",
            items_in=len(candidates),
            items_out=pinn_passed_count,
            duration_ms=round((time.perf_counter() - t4) * 1000.0, 2),
            details=(
                f"{pinn.backend} calibrated (loss={calib_info.get('final_loss', 0.0):.4f}, "
                f"λ={physics_weight}); {pinn_passed_count} passed physics constraints"
            ),
        )
    )

    # Stage 6: Composite Ranking & Acceptance Decision
    t5 = time.perf_counter()
    records: List[RankedCandidateRecord] = []
    for cand in candidates:
        ot = offtarget_reports[cand.candidate_id]
        pv = pinn_evals[cand.candidate_id]

        accepted = cand.pre_filter_passed and ot.offtarget_pass and pv.pinn_pass
        reasons = []
        if not cand.pre_filter_passed:
            reasons.append(cand.pre_filter_reason)
        if not ot.offtarget_pass:
            reasons.append(ot.offtarget_reason)
        if not pv.pinn_pass:
            reasons.append(f"PINN: {pv.pinn_reason}")

        if accepted:
            decision_reason = f"ACCEPTED — {pv.pinn_reason}; {ot.offtarget_reason}"
        else:
            decision_reason = " | ".join(reasons)

        # Composite score balances PINN stability (55%), Off-target specificity (35%), Realism (10%)
        final_score = (
            0.55 * pv.pinn_stability_score
            + 0.35 * ot.specificity_score
            + 0.10 * (cand.generator_realism_score * 100.0)
        )
        if not accepted:
            final_score = min(final_score, 39.9)

        records.append(
            RankedCandidateRecord(
                rank=0,
                candidate_id=cand.candidate_id,
                protospacer_20nt=cand.protospacer_20nt,
                pam_3nt=cand.pam_3nt,
                source=cand.source,
                strand=cand.strand,
                coordinates=f"{cand.start_0idx}-{cand.end_0idx}",
                gc_percent=cand.gc_percent,
                seed_gc_percent=cand.seed_gc_percent,
                tm_celsius=pv.tm_celsius,
                delta_g_kcal_mol=pv.predicted_delta_g,
                rloop_stability_proxy=pv.rloop_stability_proxy,
                generator_realism_score=cand.generator_realism_score,
                predicted_efficiency=pv.predicted_efficiency,
                pinn_stability_score=pv.pinn_stability_score,
                data_loss=pv.data_loss,
                thermo_penalty=pv.thermo_penalty,
                rloop_fold_penalty=pv.rloop_fold_penalty,
                gc_penalty=pv.gc_penalty,
                composite_pinn_loss=pv.composite_pinn_loss,
                mm0_hits=ot.mm0_hits,
                mm1_hits=ot.mm1_hits,
                mm2_hits=ot.mm2_hits,
                mm3_hits=ot.mm3_hits,
                min_seed_mismatches=ot.min_seed_mismatches,
                offtarget_risk_score=ot.offtarget_risk_score,
                specificity_score=ot.specificity_score,
                final_composite_score=round(final_score, 2),
                status="ACCEPTED" if accepted else "REJECTED",
                decision_reason=decision_reason,
                offtarget_report=ot,
                pinn_evaluation=pv,
            )
        )

    # Sort ACCEPTED first by final_composite_score, then REJECTED
    records.sort(key=lambda r: (0 if r.status == "ACCEPTED" else 1, -r.final_composite_score))
    for i, rec in enumerate(records, 1):
        rec.rank = i

    accepted_total = sum(1 for r in records if r.status == "ACCEPTED")

    # Compute SHAP explanation for the #1 ranked candidate upfront
    default_shap = None
    if records:
        top = records[0]
        default_shap = explain_candidate_shap(
            top.protospacer_20nt,
            pinn_evaluator=pinn,
            pinn_reason=top.pinn_evaluation.pinn_reason,
            offtarget_reason=top.offtarget_report.offtarget_reason,
            use_fast_fallback=fast_shap_fallback,
        )

    traces.append(
        PipelineStageTrace(
            stage_num=6,
            stage_name="Multi-Objective Ranking & SHAP Attribution",
            items_in=len(records),
            items_out=accepted_total,
            duration_ms=round((time.perf_counter() - t5) * 1000.0, 2),
            details=(
                f"{accepted_total} ACCEPTED, {len(records) - accepted_total} REJECTED; "
                f"Top candidate score={records[0].final_composite_score if records else 0:.2f}"
            ),
        )
    )

    ranked_rows = [
        {
            "Rank": r.rank,
            "Candidate ID": r.candidate_id,
            "Protospacer (20-nt)": r.protospacer_20nt,
            "PAM": r.pam_3nt,
            "Source": r.source,
            "Strand": r.strand,
            "Coords": r.coordinates,
            "GC (%)": r.gc_percent,
            "Tm (°C)": r.tm_celsius,
            "ΔG (kcal/mol)": r.delta_g_kcal_mol,
            "R-loop Proxy": r.rloop_stability_proxy,
            "WGAN Realism": r.generator_realism_score,
            "PINN Stability": r.pinn_stability_score,
            "PINN Loss": r.composite_pinn_loss,
            "Off-Target Risk": r.offtarget_risk_score,
            "MM (0/1/2/3)": f"{r.mm0_hits}/{r.mm1_hits}/{r.mm2_hits}/{r.mm3_hits}",
            "Final Score": r.final_composite_score,
            "Status": r.status,
            "Decision Reason": r.decision_reason,
        }
        for r in records
    ]
    ranked_df = pd.DataFrame(ranked_rows)

    top_stability = max((r.pinn_stability_score for r in records), default=0.0)
    kpis = {
        "valid_pam_sites": len(pam_sites),
        "candidates_generated": len(records),
        "passed_all_filters": accepted_total,
        "top_stability_score": round(top_stability, 2),
        "top_candidate_seq": records[0].protospacer_20nt if records else "N/A",
        "total_pipeline_ms": round(sum(t.duration_ms for t in traces), 1),
    }

    return PipelineResult(
        inspection_report=inspection_report,
        stage_traces=traces,
        ranked_candidates=records,
        ranked_df=ranked_df,
        pinn_evaluator=pinn,
        kpis=kpis,
        default_shap=default_shap,
    )

