# Physics-Informed Generative AI Framework for CRISPR-Cas9 Guide RNA Design

**Department of Data Science & AI, KFUEIT**  
**Team:** Hassan Raza, Abdul Muneeb, M Husnain  
**Supervisor:** Dr. M. Shadab Alam Hashmi  

---

## Project Overview

This self-contained *in-silico* prototype demonstrates how raw DNA sequences (which visually resemble plain `"ATCG"` text) are converted into structured biophysical representations, numerical `4 × 20` tensors, WGAN-proposed guide candidates, mismatch-aware off-target screenings, Physics-Informed Neural Network (PINN) thermodynamic evaluations, and 20-position SHAP explainability attributions.

### Key Capabilities
1. **Dataset & Sequence Inspection (`src/data_inspector.py`)**
   - Supports built-in human **TP53 Exon Locus (hg38 chr17)** FASTA and **TP53 gRNA Dataset (105 sites)** CSV, plus custom FASTA/CSV uploads or raw DNA paste.
   - Reports total/valid/invalid/duplicate counts, sequence length statistics, nucleotide composition (`A/C/G/T`), GC% distribution, and a side-by-side **Raw Text View vs. Engineered Feature View** proof.
2. **Preprocessing & PAM / Tensor Encoding (`src/preprocessor.py`)**
   - Strictly validates DNA against canonical `{A, C, G, T}` bases using Biopython.
   - Scans both **forward (`+`)** and **reverse-complement (`-`)** strands for SpCas9 `NGG` PAM sites and extracts 20-nt protospacers with coordinates.
   - Encodes every 20-nt guide into a `(4, 20)` `float32` one-hot tensor (`A, C, G, T × Pos 1..20`).
3. **WGAN Candidate Generation & PINN Scoring (`src/generator_and_pinn.py`)**
   - Sequence-conditioned PyTorch WGAN-style generator proposes novel 20-nt candidates around target loci, filters duplicates/extreme GC/Pol-III `TTTT` homopolymers, and computes Wasserstein realism scores.
   - Physics-Informed Neural Network (PINN) computes $\Delta G^\circ_{37}$ duplex binding free energy, R-loop stability proxy, nearest-neighbor $T_m$, and decomposes the composite loss into **Data Loss + Thermodynamic Penalty + R-loop/Folding Penalty + GC Corridor Penalty**.
4. **Seed-Aware Off-Target Screening (`src/offtarget.py`)**
   - Screens candidates against a curated human background panel (`data/human_background_panel.fasta`) or uploaded background FASTA across `NGG` and `NAG` PAMs.
   - Explicitly separates **PAM-proximal Seed Region (Pos 11–20)** vs **Distal Region (Pos 1–10)** mismatches.
   - *Scaling Note:* Designed as a fast interactive subset screener; scales to the full 3.2 GB NCBI GRCh38 genome via 2-bit bit-packed 12-mer seed indexing and chunked Bowtie2/Cas-OFFinder streaming.
5. **SHAP Explainability (`src/explainer.py`)**
   - Computes 20-position SHAP attributions (`shap.KernelExplainer`, with deterministic marginal fallback) revealing which bases/positions drive stability up or down.
6. **Interactive Streamlit UI (`app.py`)**
   - Top KPI cards, 3 structured presentation tabs, interactive Plotly charts, accepted/rejected audit reasons, and CSV/JSON export.

---

## Folder Structure

```text
fyp demo/
├── app.py                        # Interactive Streamlit UI
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation & demo guide
├── data/
│   ├── tp53_target_locus.fasta   # Real human TP53 exon blocks (hg38 chr17)
│   ├── tp53_grna_dataset.csv     # 105 real human TP53 gRNA screening records
│   └── human_background_panel.fasta # Curated human paralog/housekeeping off-target panel
├── src/
│   ├── __init__.py
│   ├── data_inspector.py         # Module 1: Inspection & Raw-vs-Engineered proof
│   ├── preprocessor.py           # Module 2: Validation, +/- NGG PAM scan, 4x20 encoding
│   ├── generator_and_pinn.py     # Module 3: WGAN generator + PINN physics-loss evaluator
│   ├── offtarget.py              # Module 4: Seed/distal mismatch-aware screener
│   ├── explainer.py              # Module 5: 20-position SHAP attribution
│   └── pipeline.py               # End-to-end 6-stage orchestrator + JSON/CSV export
└── tests/
    └── test_pipeline.py          # Automated verification test suite
```

---

## How to Run (Quick Start)

1. **Install dependencies** (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run automated verification tests**:
   ```powershell
   python -m pytest tests/test_pipeline.py -v
   ```
   *(or `python tests/test_pipeline.py`)*
3. **Launch the Streamlit interactive app**:
   ```powershell
   streamlit run app.py
   ```
   Open the local URL printed in the terminal (usually `http://localhost:8501`).

