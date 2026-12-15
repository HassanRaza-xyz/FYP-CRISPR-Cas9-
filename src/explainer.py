"""Explainability Module using SHAP (20-Position Nucleotide Attribution).

Computes per-position SHAP values across all 20 protospacer positions (Pos 1..20)
against the Physics-Informed Neural Network (PINN) evaluator, highlighting how
PAM-proximal Seed bases (Pos 11-20) vs Distal bases (Pos 1-10) push predicted
stability/efficiency UP or DOWN. Includes a fast deterministic occlusion fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.generator_and_pinn import CRISPRPINNEvaluator
from src.preprocessor import NUCLEOTIDE_ORDER, one_hot_encode_4x20

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover
    SHAP_AVAILABLE = False
    shap = None  # type: ignore


@dataclass
class SHAPExplanation:
    """Position-level and base-level attribution summary for a 20-nt gRNA."""

    protospacer_20nt: str
    base_value: float
    predicted_score: float
    position_shap: List[float]        # length 20 (Pos 1..20)
    base_by_pos_matrix: np.ndarray    # shape (4, 20) attribution matrix
    seed_contribution_sum: float      # sum of Pos 11..20 SHAP
    distal_contribution_sum: float    # sum of Pos 1..10 SHAP
    top_positive_positions: List[str]
    top_negative_positions: List[str]
    narrative_explanation: str
    method_used: str


def _build_narrative(
    proto: str,
    pos_shap: np.ndarray,
    predicted_score: float,
    pinn_reason: str,
    offtarget_reason: str,
) -> Tuple[List[str], List[str], str]:
    """Generate a clear, supervisor-ready biological explanation from SHAP values."""
    ranked_pos = sorted(range(20), key=lambda i: pos_shap[i], reverse=True)
    top_pos = [
        f"Pos {i + 1} ({proto[i]}, {'Seed' if i >= 10 else 'Distal'}): {pos_shap[i]:+.2f}"
        for i in ranked_pos[:3]
        if pos_shap[i] > 0
    ]
    top_neg = [
        f"Pos {i + 1} ({proto[i]}, {'Seed' if i >= 10 else 'Distal'}): {pos_shap[i]:+.2f}"
        for i in reversed(ranked_pos[-3:])
        if pos_shap[i] < 0
    ]

    seed_sum = float(np.sum(pos_shap[10:20]))
    distal_sum = float(np.sum(pos_shap[0:10]))

    parts = [
        f"PINN stability score is {predicted_score:.1f}/100.",
        f"PAM-proximal Seed Region (Pos 11-20) net attribution is {seed_sum:+.2f}, while Distal Region (Pos 1-10) is {distal_sum:+.2f}.",
    ]
    if top_pos:
        parts.append(f"Strongest positive drivers: {', '.join(top_pos)}.")
    if top_neg:
        parts.append(f"Main negative drivers: {', '.join(top_neg)}.")
    parts.append(f"Biophysics: {pinn_reason}. Off-target: {offtarget_reason}.")

    return top_pos, top_neg, " ".join(parts)


def explain_candidate_shap(
    protospacer_20nt: str,
    pinn_evaluator: CRISPRPINNEvaluator,
    pinn_reason: str = "Evaluated via PINN",
    offtarget_reason: str = "Screened",
    use_fast_fallback: bool = False,
) -> SHAPExplanation:
    """Compute 20-position SHAP attribution for a candidate gRNA using the PINN scorer."""
    proto = protospacer_20nt.upper()
    cand_tensor = one_hot_encode_4x20(proto)  # (4, 20)
    neutral_tensor = np.full((4, 20), 0.25, dtype=np.float32)

    def _mask_to_tensors(mask_batch: np.ndarray) -> np.ndarray:
        # mask_batch shape: (M, 20) with 1 -> candidate base, 0 -> neutral 0.25 distribution
        m = np.asarray(mask_batch, dtype=np.float32)
        if m.ndim == 1:
            m = m[None, :]
        out = np.empty((m.shape[0], 4, 20), dtype=np.float32)
        for row_idx in range(m.shape[0]):
            w = m[row_idx][None, :]  # (1, 20)
            out[row_idx] = w * cand_tensor + (1.0 - w) * neutral_tensor
        return out

    def _predict_from_mask(mask_batch: np.ndarray) -> np.ndarray:
        tensors = _mask_to_tensors(mask_batch)
        return pinn_evaluator.score_continuous_4x20_batch(tensors)

    base_score = float(_predict_from_mask(np.zeros((1, 20), dtype=np.float32))[0])
    actual_score = float(_predict_from_mask(np.ones((1, 20), dtype=np.float32))[0])

    method_used = "SHAP KernelExplainer (20-nt Coalition)"
    if SHAP_AVAILABLE and not use_fast_fallback:
        try:
            background = np.zeros((1, 20), dtype=np.float32)
            explainer = shap.KernelExplainer(_predict_from_mask, background)
            shap_vals = explainer.shap_values(
                np.ones((1, 20), dtype=np.float32),
                nsamples=120,
                silent=True,
            )
            pos_shap = np.asarray(shap_vals, dtype=np.float32).reshape(-1)[:20]
        except Exception:
            pos_shap = _deterministic_marginal_attribution(cand_tensor, neutral_tensor, pinn_evaluator)
            method_used = "Deterministic Marginal Attribution Fallback"
    else:
        pos_shap = _deterministic_marginal_attribution(cand_tensor, neutral_tensor, pinn_evaluator)
        method_used = "Fast Deterministic Attribution (Baseline Toggle)"

    # Map each position's SHAP contribution onto the active nucleotide row in (4, 20)
    base_matrix = np.zeros((4, 20), dtype=np.float32)
    for col in range(20):
        base_idx = NUCLEOTIDE_ORDER.index(proto[col])
        base_matrix[base_idx, col] = pos_shap[col]

    top_pos, top_neg, narrative = _build_narrative(
        proto, pos_shap, actual_score, pinn_reason, offtarget_reason
    )

    return SHAPExplanation(
        protospacer_20nt=proto,
        base_value=round(base_score, 2),
        predicted_score=round(actual_score, 2),
        position_shap=[round(float(v), 3) for v in pos_shap],
        base_by_pos_matrix=base_matrix,
        seed_contribution_sum=round(float(np.sum(pos_shap[10:20])), 3),
        distal_contribution_sum=round(float(np.sum(pos_shap[0:10])), 3),
        top_positive_positions=top_pos,
        top_negative_positions=top_neg,
        narrative_explanation=narrative,
        method_used=method_used,
    )


def _deterministic_marginal_attribution(
    cand_tensor: np.ndarray,
    neutral_tensor: np.ndarray,
    pinn_evaluator: CRISPRPINNEvaluator,
) -> np.ndarray:
    """Fast exact leave-one-position-out attribution scaled to match score delta."""
    full_score = float(pinn_evaluator.score_continuous_4x20_batch(cand_tensor[None, ...])[0])
    base_score = float(pinn_evaluator.score_continuous_4x20_batch(neutral_tensor[None, ...])[0])

    ablated_batch = []
    for pos in range(20):
        t = cand_tensor.copy()
        t[:, pos] = neutral_tensor[:, pos]
        ablated_batch.append(t)
    ablated_scores = pinn_evaluator.score_continuous_4x20_batch(np.stack(ablated_batch))
    raw_attr = full_score - ablated_scores

    raw_sum = float(np.sum(raw_attr))
    target_diff = full_score - base_score
    if abs(raw_sum) > 1e-5:
        raw_attr = raw_attr * (target_diff / raw_sum)
    return raw_attr.astype(np.float32)
