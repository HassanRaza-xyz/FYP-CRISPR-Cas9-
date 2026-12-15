"""Interactive Streamlit Prototype for Physics-Informed CRISPR-Cas9 gRNA Design.

Department of Data Science & AI, KFUEIT
Team: Hassan Raza, Abdul Muneeb, M Husnain
Supervisor: Dr. M. Shadab Alam Hashmi
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_inspector import (
    DatasetInspectionReport,
    inspect_csv_bytes,
    inspect_fasta_text,
    load_builtin_tp53_csv,
    load_builtin_tp53_fasta,
)
from src.explainer import explain_candidate_shap
from src.offtarget import GRCH38_SCALING_NOTE
from src.pipeline import PipelineResult, run_crispr_pipeline
from src.preprocessor import NUCLEOTIDE_ORDER, one_hot_encode_4x20

st.set_page_config(
    page_title="CRISPR-Cas9 PINN + WGAN gRNA Designer | KFUEIT FYP",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling for academic demo clarity
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border-left: 6px solid #38bdf8;
    }
    .hero-banner h2 { margin: 0 0 0.3rem 0; font-size: 1.45rem; color: #ffffff; }
    .hero-banner p { margin: 0; font-size: 0.9rem; color: #cbd5e1; }
    .proof-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 1rem;
        font-family: monospace;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-banner">
        <h2>🧬 Physics-Informed Generative AI Framework for CRISPR-Cas9 Guide RNA Design</h2>
        <p><strong>Department of Data Science &amp; AI, KFUEIT</strong> &nbsp;|&nbsp;
        <strong>Team:</strong> Hassan Raza, Abdul Muneeb, M Husnain &nbsp;|&nbsp;
        <strong>Supervisor:</strong> Dr. M. Shadab Alam Hashmi</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def _load_inspection_from_sidebar(
    source_option: str,
    uploaded_file,
    pasted_seq: str,
) -> DatasetInspectionReport:
    """Load and validate user-selected dataset or fall back cleanly to built-in TP53 data."""
    if source_option == "Built-in TP53 Exon Locus (hg38 FASTA)":
        return load_builtin_tp53_fasta()
    if source_option == "Built-in TP53 gRNA Dataset (105 sites CSV)":
        return load_builtin_tp53_csv()
    if source_option == "Upload Custom FASTA / CSV":
        if uploaded_file is None:
            st.sidebar.info("No file uploaded yet — showing Built-in TP53 Exon FASTA.")
            return load_builtin_tp53_fasta()
        name = uploaded_file.name.lower()
        raw_bytes = uploaded_file.getvalue()
        if name.endswith(".csv"):
            return inspect_csv_bytes(raw_bytes, source_name=uploaded_file.name)
        return inspect_fasta_text(raw_bytes.decode("utf-8", errors="replace"), source_name=uploaded_file.name)
    # Paste Raw DNA Sequence
    if pasted_seq.strip():
        return inspect_fasta_text(pasted_seq, source_name="Pasted DNA / FASTA Input")
    return load_builtin_tp53_fasta()


# --- Sidebar Controls ---
st.sidebar.header("1. Biological Input Source")
input_option = st.sidebar.radio(
    "Choose dataset / sequence:",
    [
        "Built-in TP53 Exon Locus (hg38 FASTA)",
        "Built-in TP53 gRNA Dataset (105 sites CSV)",
        "Upload Custom FASTA / CSV",
        "Paste Raw DNA Sequence",
    ],
)

uploaded_main = None
pasted_text = ""
if input_option == "Upload Custom FASTA / CSV":
    uploaded_main = st.sidebar.file_uploader(
        "Upload FASTA (.fasta/.fa/.txt) or gRNA CSV (.csv)",
        type=["fasta", "fa", "fna", "txt", "csv"],
    )
elif input_option == "Paste Raw DNA Sequence":
    pasted_text = st.sidebar.text_area(
        "Paste DNA sequence (>= 23 nt) or FASTA:",
        value=">Custom_TP53_Snippet\nCCAGCTGCTCACCATCGCTATCTGAGCAGCGCTCATGGTGGGGGCAGCGCCTCACAACCTCCGTCATGTG",
        height=120,
    )

with st.sidebar.expander("2. Off-Target Background & Model Settings", expanded=True):
    bg_upload = st.file_uploader(
        "Optional Background FASTA (defaults to human TP53/paralog/housekeeping panel)",
        type=["fasta", "fa", "txt"],
    )
    gen_mode = st.selectbox("Generator Mode", ["WGAN-GP Prototype", "Quick Baseline"])
    num_novel = st.slider("Novel Candidates to Propose", min_value=2, max_value=20, value=10, step=1)
    max_mm = st.slider("Off-Target Max Mismatches", min_value=1, max_value=4, value=3, step=1)
    physics_lambda = st.slider("PINN Physics Penalty Weight (λ)", min_value=0.1, max_value=1.5, value=0.5, step=0.1)
    fast_shap = st.checkbox("Fast Deterministic SHAP Mode", value=False)

run_clicked = st.sidebar.button("🚀 Run CRISPR-PINN Pipeline", type="primary", use_container_width=True)

# Load & run pipeline (auto-runs cleanly on startup and whenever inputs/button change)
try:
    inspection = _load_inspection_from_sidebar(input_option, uploaded_main, pasted_text)
except Exception as exc:
    st.error(f"Input parsing error: {exc}. Falling back to built-in TP53 Exon FASTA.")
    inspection = load_builtin_tp53_fasta()

custom_bg_text = bg_upload.getvalue().decode("utf-8", errors="replace") if bg_upload is not None else None

if inspection.valid_records == 0 or not inspection.discovered_pam_sites:
    st.warning(
        "No valid >=23-nt sequences with SpCas9 `NGG` PAM sites were found in the current input. "
        "Please check Tab 1 validation details or switch back to the built-in TP53 sample."
    )
    result: PipelineResult | None = None
else:
    result = run_crispr_pipeline(
        inspection_report=inspection,
        generator_mode=gen_mode,
        num_novel_candidates=num_novel,
        max_offtarget_mismatches=max_mm,
        physics_weight=physics_lambda,
        custom_background_fasta=custom_bg_text,
        fast_shap_fallback=fast_shap,
    )

# --- Top KPI Cards ---
k1, k2, k3, k4 = st.columns(4)
if result is not None:
    k1.metric("Valid PAM Sites Found", f"{result.kpis['valid_pam_sites']}")
    k2.metric("Candidates Evaluated", f"{result.kpis['candidates_generated']}")
    k3.metric("Passed Off-Target & PINN", f"{result.kpis['passed_all_filters']}")
    k4.metric("Top Stability Score", f"{result.kpis['top_stability_score']:.1f} / 100")
else:
    k1.metric("Valid PAM Sites Found", "0")
    k2.metric("Candidates Evaluated", "0")
    k3.metric("Passed Off-Target & PINN", "0")
    k4.metric("Top Stability Score", "N/A")

st.caption(
    f"**Active Input:** `{inspection.source_name}` ({inspection.input_mode}) "
    + (f"| **Pipeline Runtime:** `{result.kpis['total_pipeline_ms']} ms`" if result else "")
)

# --- 3 Main Tabs ---
tab1, tab2, tab3 = st.tabs(
    [
        "📊 1. Dataset & Raw-to-Feature Proof",
        "⚙️ 2. Pipeline Run & Ranked gRNAs",
        "🔍 3. SHAP Explainability & Thermodynamics",
    ]
)

# ==============================================================================
# TAB 1: Dataset & Raw-to-Feature Proof
# ==============================================================================
with tab1:
    st.subheader("Dataset & Sequence Intelligence")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Records", inspection.total_records)
    m2.metric("Valid Sequences", inspection.valid_records)
    m3.metric("Invalid Sequences", inspection.invalid_records)
    m4.metric("Duplicates", inspection.duplicate_records)
    m5.metric(
        "Length (Min / Mean / Max)",
        f"{int(inspection.length_stats['min'])} / {inspection.length_stats['mean']:.0f} / {int(inspection.length_stats['max'])} nt",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        comp_df = pd.DataFrame(
            {
                "Base": list(inspection.nucleotide_counts.keys()),
                "Count": list(inspection.nucleotide_counts.values()),
                "Percentage (%)": list(inspection.nucleotide_percentages.values()),
            }
        )
        fig_comp = px.bar(
            comp_df,
            x="Base",
            y="Percentage (%)",
            text="Count",
            color="Base",
            title="Nucleotide Composition (A / C / G / T)",
            color_discrete_map={
                "A": "#22c55e",
                "C": "#3b82f6",
                "G": "#f59e0b",
                "T": "#ef4444",
                "Other/N": "#64748b",
            },
        )
        fig_comp.update_layout(height=320, showlegend=False)
        st.plotly_chart(fig_comp, use_container_width=True)

    with c_right:
        if inspection.gc_distribution:
            fig_gc = px.histogram(
                x=inspection.gc_distribution,
                nbins=15,
                labels={"x": "GC Content (%)"},
                title="GC% Distribution Across Valid Sequences",
                color_discrete_sequence=["#0ea5e9"],
            )
            fig_gc.add_vrect(x0=40, x1=70, fillcolor="green", opacity=0.1, line_width=0, annotation_text="Optimal 40–70% GC")
            fig_gc.update_layout(height=320, yaxis_title="Record Count")
            st.plotly_chart(fig_gc, use_container_width=True)
        else:
            st.info("No valid sequences available to plot GC% distribution.")

    st.divider()
    st.subheader("Proof: From Raw 'ABC/ATCG' Text to Numerical Tensors & Biophysical Features")
    proof = inspection.raw_vs_engineered_example
    if proof is not None:
        raw_col, eng_col = st.columns(2)
        with raw_col:
            st.markdown("#### 📄 Raw Text View (Before Processing)")
            st.info(
                f"To a standard text viewer, `{proof['record_id']}` ({proof['raw_char_count']} chars) "
                "looks like plain 'ABC' characters:"
            )
            st.code(proof["raw_text_view"], language="text")
            st.caption(
                "No strand orientation, no Cas9 PAM cut-site awareness, no thermodynamic binding energy, "
                "and cannot be fed directly into a neural network."
            )

        with eng_col:
            st.markdown("#### 🧪 Engineered Biophysical & Tensor View (After Module 1 & 2)")
            bm = proof["biophysical_metrics"]
            st.success(
                f"**PAM Sites Discovered in Dataset:** {proof['total_pam_hits_in_dataset']}  |  "
                f"**Sample Coordinates:** `{proof['coordinates']}` (Strand `{proof['strand']}`)"
            )
            e1, e2, e3 = st.columns(3)
            e1.metric("20-nt Protospacer + PAM", f"...{proof['protospacer_20nt'][-6:]} + {proof['pam_3nt']}")
            e2.metric("GC% / Seed GC%", f"{bm['gc_percent']}% / {bm['seed_gc_percent']}%")
            e3.metric("Tm_NN / ΔG°37", f"{bm['tm_celsius']} °C | {bm['delta_g_kcal_mol']} kcal/mol")
            st.code(
                f"Protospacer (5'->3'): {proof['protospacer_20nt']}  [PAM: {proof['pam_3nt']}]\n"
                f"Max Homopolymer Run : {bm['max_homopolymer']} nt  |  Self-Complementarity: {bm['self_complementarity']}\n"
                f"Encoded Tensor Shape: {tuple(proof['tensor_shape'])} (float32 channels: A, C, G, T)",
                language="text",
            )

        st.markdown("#### 🔢 4 × 20 One-Hot Tensor Representation (Visualizing Discrete Letters → Numerical Matrix)")
        tensor = proof["tensor_4x20"]
        pos_labels = [f"P{i + 1}:{b}" for i, b in enumerate(proof["protospacer_20nt"])]
        fig_oh = go.Figure(
            data=go.Heatmap(
                z=tensor,
                x=pos_labels,
                y=list(NUCLEOTIDE_ORDER),
                colorscale=[[0.0, "#f1f5f9"], [1.0, "#0284c7"]],
                showscale=False,
                text=tensor.astype(int),
                texttemplate="%{text}",
                hovertemplate="Base %{y} at %{x} = %{z}<extra></extra>",
            )
        )
        fig_oh.add_vrect(
            x0=9.5, x1=19.5,
            line_width=2, line_dash="dash", line_color="#f97316",
            annotation_text="Seed Region (Pos 11–20, PAM-proximal)",
            annotation_position="top left",
        )
        fig_oh.update_layout(height=240, margin=dict(l=30, r=20, t=40, b=30))
        st.plotly_chart(fig_oh, use_container_width=True)

        with st.expander("View Raw 4 × 20 Tensor Matrix Table"):
            st.dataframe(proof["tensor_df"], use_container_width=True)

    with st.expander("View Per-Record Validation & PAM Scan Summary Table"):
        st.dataframe(inspection.records_table, use_container_width=True)


# ==============================================================================
# TAB 2: Pipeline Run & Ranked gRNAs
# ==============================================================================
with tab2:
    if result is None:
        st.warning("Run the pipeline with valid DNA sequences to inspect ranked gRNA outputs.")
    else:
        st.subheader("Step-by-Step Execution Trace")
        trace_df = pd.DataFrame(
            [
                {
                    "Stage": f"{t.stage_num}. {t.stage_name}",
                    "Input Count": t.items_in,
                    "Output Count": t.items_out,
                    "Time (ms)": t.duration_ms,
                    "Execution Details": t.details,
                }
                for t in result.stage_traces
            ]
        )
        st.dataframe(trace_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Ranked gRNA Candidates (Accepted & Rejected with Explicit Reasons)")
        f_col1, f_col2, f_col3 = st.columns([2, 1, 1])
        with f_col1:
            status_filter = st.radio(
                "Filter candidates by decision status:",
                ["All Candidates", "ACCEPTED Only", "REJECTED Only"],
                horizontal=True,
            )
        with f_col2:
            csv_bytes = result.ranked_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Export Ranked CSV",
                data=csv_bytes,
                file_name="crispr_pinn_ranked_grnas.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with f_col3:
            json_bytes = result.to_json_string().encode("utf-8")
            st.download_button(
                "⬇️ Export Full JSON",
                data=json_bytes,
                file_name="crispr_pinn_pipeline_report.json",
                mime="application/json",
                use_container_width=True,
            )

        df_show = result.ranked_df.copy()
        if status_filter == "ACCEPTED Only":
            df_show = df_show[df_show["Status"] == "ACCEPTED"]
        elif status_filter == "REJECTED Only":
            df_show = df_show[df_show["Status"] == "REJECTED"]

        def _highlight_status(val: str) -> str:
            if val == "ACCEPTED":
                return "background-color: #dcfce7; color: #166534; font-weight: bold;"
            if val == "REJECTED":
                return "background-color: #fee2e2; color: #991b1b; font-weight: bold;"
            return ""

        styled_df = df_show.style.map(_highlight_status, subset=["Status"])
        st.dataframe(styled_df, use_container_width=True, hide_index=True, height=380)

        st.divider()
        st.subheader("Physics-Informed Loss Breakdown (Why Physics Penalizes Unstable Sequences)")
        # Show top 6 accepted + up to 4 rejected candidates in the loss breakdown chart
        accepted_recs = [r for r in result.ranked_candidates if r.status == "ACCEPTED"][:6]
        rejected_recs = [r for r in result.ranked_candidates if r.status == "REJECTED"][:4]
        sample_recs = accepted_recs + rejected_recs
        if sample_recs:
            loss_rows = []
            for r in sample_recs:
                tag = f"#{r.rank} [{r.status[:3]}] {r.protospacer_20nt[:8]}.."
                loss_rows.extend(
                    [
                        {"Candidate": tag, "Loss Term": "Data Loss", "Value": r.data_loss},
                        {"Candidate": tag, "Loss Term": "Thermo Penalty (ΔG/Tm)", "Value": r.thermo_penalty},
                        {"Candidate": tag, "Loss Term": "R-loop / Fold Penalty", "Value": r.rloop_fold_penalty},
                        {"Candidate": tag, "Loss Term": "GC Corridor Penalty", "Value": r.gc_penalty},
                    ]
                )
            loss_df = pd.DataFrame(loss_rows)
            fig_loss = px.bar(
                loss_df,
                x="Candidate",
                y="Value",
                color="Loss Term",
                barmode="stack",
                title="PINN Composite Loss Decomposition (Lower Penalty = Higher Biophysical Stability)",
                color_discrete_map={
                    "Data Loss": "#3b82f6",
                    "Thermo Penalty (ΔG/Tm)": "#f59e0b",
                    "R-loop / Fold Penalty": "#ef4444",
                    "GC Corridor Penalty": "#8b5cf6",
                },
            )
            fig_loss.update_layout(height=360, xaxis_tickangle=-20)
            st.plotly_chart(fig_loss, use_container_width=True)


# ==============================================================================
# TAB 3: SHAP Explainability & Thermodynamics
# ==============================================================================
with tab3:
    if result is None or not result.ranked_candidates:
        st.warning("Run the pipeline first to inspect SHAP explanations and thermodynamics.")
    else:
        st.subheader("Interactive Candidate Explainability & Biophysical Audit")
        options = {
            f"Rank #{r.rank} | {r.status} | {r.candidate_id} | {r.protospacer_20nt} (Score: {r.final_composite_score})": r
            for r in result.ranked_candidates
        }
        selected_label = st.selectbox("Select any Accepted or Rejected candidate to explain:", list(options.keys()))
        sel = options[selected_label]

        with st.spinner("Computing 20-position SHAP attributions..."):
            if result.default_shap is not None and sel.rank == 1:
                shap_exp = result.default_shap
            else:
                shap_exp = explain_candidate_shap(
                    sel.protospacer_20nt,
                    pinn_evaluator=result.pinn_evaluator,
                    pinn_reason=sel.pinn_evaluation.pinn_reason,
                    offtarget_reason=sel.offtarget_report.offtarget_reason,
                    use_fast_fallback=fast_shap,
                )

        # Narrative summary box
        if sel.status == "ACCEPTED":
            st.success(f"**Decision ({sel.status}):** {shap_exp.narrative_explanation}")
        else:
            st.error(f"**Decision ({sel.status}):** {sel.decision_reason}  \n**SHAP Context:** {shap_exp.narrative_explanation}")

        # KPI breakdown for selected candidate
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("PINN Stability", f"{sel.pinn_stability_score:.1f} / 100")
        c2.metric("Duplex ΔG°37", f"{sel.delta_g_kcal_mol:.2f} kcal/mol")
        c3.metric("Melting Temp (Tm)", f"{sel.tm_celsius:.1f} °C")
        c4.metric("R-loop Proxy", f"{sel.rloop_stability_proxy:.2f}")
        c5.metric("Off-Target Risk", f"{sel.offtarget_risk_score:.1f} / 100")

        # 20-Position SHAP Bar Chart
        pos_labels = [f"P{i + 1}:{b}" for i, b in enumerate(sel.protospacer_20nt)]
        shap_vals = shap_exp.position_shap
        bar_colors = ["#16a34a" if v >= 0 else "#dc2626" for v in shap_vals]

        fig_shap = go.Figure()
        fig_shap.add_trace(
            go.Bar(
                x=pos_labels,
                y=shap_vals,
                marker_color=bar_colors,
                text=[f"{v:+.2f}" for v in shap_vals],
                textposition="outside",
                hovertemplate="Position %{x}<br>SHAP Contribution: %{y:+.3f}<extra></extra>",
            )
        )
        fig_shap.add_vrect(
            x0=-0.5, x1=9.5,
            fillcolor="#e2e8f0", opacity=0.3, line_width=0,
            annotation_text=f"Distal Region (Pos 1–10) | Sum: {shap_exp.distal_contribution_sum:+.2f}",
            annotation_position="top left",
        )
        fig_shap.add_vrect(
            x0=9.5, x1=19.5,
            fillcolor="#fed7aa", opacity=0.3, line_width=1, line_dash="dash", line_color="#ea580c",
            annotation_text=f"Seed Region (Pos 11–20, PAM-proximal) | Sum: {shap_exp.seed_contribution_sum:+.2f}",
            annotation_position="top right",
        )
        fig_shap.update_layout(
            title=f"20-Position SHAP Attribution ({shap_exp.method_used}) — Base Score: {shap_exp.base_value:.1f} → Output: {shap_exp.predicted_score:.1f}",
            yaxis_title="SHAP Contribution to PINN Score",
            xaxis_title="Protospacer Position (5' → 3', adjacent to NGG PAM)",
            height=390,
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        left_sub, right_sub = st.columns(2)
        with left_sub:
            st.markdown("#### Nucleotide × Position Attribution Matrix (4 × 20)")
            fig_mat = go.Figure(
                data=go.Heatmap(
                    z=shap_exp.base_by_pos_matrix,
                    x=pos_labels,
                    y=list(NUCLEOTIDE_ORDER),
                    colorscale="RdYlGn",
                    zmid=0.0,
                    hovertemplate="Base %{y} at %{x}: SHAP %{z:+.3f}<extra></extra>",
                )
            )
            fig_mat.update_layout(height=260, margin=dict(l=30, r=20, t=30, b=30))
            st.plotly_chart(fig_mat, use_container_width=True)

        with right_sub:
            st.markdown("#### Seed vs. Distal Off-Target Screening Details")
            ot = sel.offtarget_report
            st.write(
                f"- **MM Counts (0 / 1 / 2 / 3 MM):** `{ot.mm0_hits} / {ot.mm1_hits} / {ot.mm2_hits} / {ot.mm3_hits}`\n"
                f"- **Closest Hit Seed MM (Pos 11–20):** `{ot.min_seed_mismatches}` | **Distal MM (Pos 1–10):** `{ot.min_distal_mismatches}`\n"
                f"- **Loci / PAM Sites Scanned:** `{ot.background_loci_scanned} loci ({ot.background_pam_sites_scanned} sites)`"
            )
            if ot.top_hits:
                hits_df = pd.DataFrame(
                    [
                        {
                            "Background Locus": h.locus_id,
                            "PAM": h.pam_3nt,
                            "Total MM": h.total_mismatches,
                            "Seed MM (11-20)": h.seed_mismatches,
                            "Distal MM (1-10)": h.distal_mismatches,
                            "MM Pos": ", ".join(map(str, h.mismatch_positions_1idx)) or "Exact Match",
                            "Hit Risk": h.hit_risk_weight,
                        }
                        for h in ot.top_hits
                    ]
                )
                st.dataframe(hits_df, use_container_width=True, hide_index=True)
            else:
                st.info("Zero off-target hits within mismatch threshold in the scanned panel.")

        st.info(f"**Genome Scaling Architecture Note:** {result.scaling_note}")

