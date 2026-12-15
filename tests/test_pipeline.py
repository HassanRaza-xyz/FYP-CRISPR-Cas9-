"""End-to-end verification tests for the CRISPR-Cas9 PINN + WGAN prototype."""

from __future__ import annotations

import os
import sys

import numpy as np

# Ensure project root is importable regardless of test runner cwd
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_inspector import (
    inspect_fasta_text,
    load_builtin_tp53_csv,
    load_builtin_tp53_fasta,
)
from src.explainer import explain_candidate_shap
from src.pipeline import run_crispr_pipeline
from src.preprocessor import (
    one_hot_encode_4x20,
    scan_pam_sites,
    validate_dna_sequence,
)


def test_dna_validation_and_pam_bidirectional() -> None:
    ok, _, _ = validate_dna_sequence("CGCTATCTGAGCAGCGCTCATGG")
    assert ok

    bad_ok, _, bad_msg = validate_dna_sequence("CGCTATCTGAGCAGCGCTCATGXYZ")
    assert not bad_ok
    assert "Invalid non-ACGT" in bad_msg

    # Construct sequence containing both forward AGG and reverse-complement CC(T) -> AGG
    seq = "ATCGATCGATCGATCGATCGAGGTTTTCCTCGATCGATCGATCGATCGAT"
    sites = scan_pam_sites(seq, seq_id="UnitTest")
    strands = {s.strand for s in sites}
    assert "+" in strands
    assert "-" in strands

    tensor = one_hot_encode_4x20(sites[0].protospacer_20nt)
    assert tensor.shape == (4, 20)
    assert np.allclose(tensor.sum(axis=0), np.ones(20))


def test_builtin_datasets_and_pipeline_fasta() -> None:
    report = load_builtin_tp53_fasta()
    assert report.valid_records >= 1
    assert len(report.discovered_pam_sites) > 10
    assert report.raw_vs_engineered_example is not None
    assert report.raw_vs_engineered_example["tensor_shape"] == [4, 20]

    res = run_crispr_pipeline(report, num_novel_candidates=6)
    assert res.kpis["valid_pam_sites"] == len(report.discovered_pam_sites)
    assert res.kpis["candidates_generated"] > 0
    assert res.kpis["passed_all_filters"] >= 1
    assert len(res.stage_traces) == 6
    assert res.default_shap is not None
    assert len(res.default_shap.position_shap) == 20
    assert "candidates" in res.to_json_string()


def test_builtin_csv_and_shap_explainer() -> None:
    csv_report = load_builtin_tp53_csv()
    assert csv_report.total_records == 105
    assert csv_report.valid_records == 105

    res = run_crispr_pipeline(csv_report, num_novel_candidates=4, fast_shap_fallback=True)
    assert res.kpis["passed_all_filters"] >= 1
    top = res.ranked_candidates[0]
    exp = explain_candidate_shap(
        top.protospacer_20nt,
        pinn_evaluator=res.pinn_evaluator,
        use_fast_fallback=False,
    )
    assert len(exp.position_shap) == 20
    assert exp.base_by_pos_matrix.shape == (4, 20)


def test_invalid_and_duplicate_fasta_handling() -> None:
    noisy_fasta = (
        ">Valid_1\n"
        "CCAGCTGCTCACCATCGCTATCTGAGCAGCGCTCATGGTGGGGGCAGCGC\n"
        ">Valid_Duplicate\n"
        "CCAGCTGCTCACCATCGCTATCTGAGCAGCGCTCATGGTGGGGGCAGCGC\n"
        ">Invalid_Chars\n"
        "CCAGCTGCTCACCATXXXTCTGAGCAGCGCTCATGG\n"
    )
    rep = inspect_fasta_text(noisy_fasta, source_name="Noisy Test")
    assert rep.total_records == 3
    assert rep.valid_records == 2
    assert rep.invalid_records == 1
    assert rep.duplicate_records == 1


if __name__ == "__main__":
    test_dna_validation_and_pam_bidirectional()
    test_builtin_datasets_and_pipeline_fasta()
    test_builtin_csv_and_shap_explainer()
    test_invalid_and_duplicate_fasta_handling()
    print("ALL VERIFICATION TESTS PASSED!")

