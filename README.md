---
title: NeuroMix-DL
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Mechanism-informed environmental neurotoxicity & mixture triage
---

# NeuroMix-DL: Mechanism-Informed Multi-Compartment Graph Learning Links Toxicokinetic Bioactivation to Eco- and Human Neurotoxicity of Environmental Chemical Mixtures

[![Live Web Server](https://img.shields.io/badge/Live%20Web%20Server-ModelScope%20Studio-0F766E.svg)](https://www.modelscope.cn/studios/jianlu6693/NeuroMix-DL)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-2.5%2B-3C2179.svg)](https://pyg.org/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](Dockerfile)

> **Live Online Web Platform (Free, No Login Required):** https://www.modelscope.cn/studios/jianlu6693/NeuroMix-DL

**NeuroMix-DL** is a leakage-audited, mechanism-informed multi-compartment graph learning framework anchored to an acyclic neurotoxicity knowledge graph (**NeuroMixKG**: 236 biological/pharmacokinetic entities, 407 directed key event relationships [KERs], 107 assay-anchored nodes). It predicts single-chemical developmental neurotoxicity (DNT), calibrated three-state binary chemical-mixture interactions (**Antagonistic / Additive / Synergistic** with Gaussian-coupled signed $\Delta_{\text{Bliss}}$), baseline-neutralized six-compartment counterfactual model reliance, and Tanimoto–Mahalanobis applicability-domain (AD) diagnostics with epistemic uncertainty directly from SMILES.

---

## Key Capabilities

- **Four-Modality Gated Cross-Modal Fusion Encoder (Layers 1–2):** Fuses multi-scale fingerprints (Morgan radius 2 + chiral radius 3 + MACCS) and 217 Z-scaled 2D RDKit descriptors, a 5-layer PyTorch Geometric `GINEConv` encoder with virtual node, jumping knowledge, and attentive pooling over 38-d atom / 10-d bond graphs, and pretrained chemical foundation models (`ChemBERTa-77M-MTR` and `MoLFormer-XL`) across 30,953 standardized chiral organic chemicals partitioned with zero structural-group or 14-character InChIKey leakage (100 evaluable upstream tasks; 91 validation-verified mechanistic concepts).
- **Audited NeuroMixKG & Endpoint-Resolved DNT Modeling (Layer 2D):** Integrates explicit hepatic CYP450 metabolism, BBB/P-gp transport, neurotransmitter MIEs, and cellular key events with both flat verified-concept bottlenecks, edge-attention `NeuroMixKG-GATv2-DAG` propagation, and nonlinear super-learners across six organismal and primary neuronal DNT cohorts.
- **Multi-Omics Cross-Attention Three-State Mixture Network (Layer 3):** Combines symmetric 4-token multi-head cross-attention, strongly regularized main-effect/interaction decomposition, isoform-matched `PK/CYP` & `BBB/P-gp` gates, and multi-omics cell-line representations (27,589 features across 59 cell lines in DrugComb) coupled to a heteroscedastic Gaussian three-state head.
- **Honest Applicability Domain & Model Reliance (Layers 4–5):** Baseline-neutralized six-compartment counterfactual model reliance paired with exact nearest-neighbor Tanimoto similarity, 91-d Mahalanobis distance, and 5-seed epistemic standard deviation.
- **Interactive SMILES Web Platform & CLI:** Zero-framework local/Docker web interface (`app/app.py`) supporting single-chemical profiling, binary-mixture three-state screening, and batch CSV triage (up to 500 compounds per run).

---

## Repository Structure

```text
NeuroMix-DL/
├── app/
│   └── app.py                                # Interactive SMILES web platform (Single, Mixture, Batch CSV)
├── data/
│   └── kg/
│       ├── neuromix_kg_v2_nodes.csv          # 236 NeuroMixKG entities
│       ├── neuromix_kg_v2_edges.csv          # 407 directed acyclic KER edges
│       └── kg_to_projector_map.json          # Assay-to-KG anchor mapping
├── examples/
│   ├── example_single_chemicals.csv          # Sample single-chemical batch CSV
│   └── example_binary_mixtures.csv           # Sample binary mixture pairs
├── neuromix/
│   ├── __init__.py
│   ├── featurizer.py                         # Organic domain guard, multi-scale FP, 38-d/10-d PyG graphs, SVG
│   ├── model.py                              # NeuroMixGatedEncoder & BilinearCrossAttentionMixtureNet
│   └── predictor.py                          # 5-seed calibrated inference, AD, counterfactuals
├── scripts/
│   ├── stage0_featurize_and_foundation.py    # Multi-scale features & chemical foundation embeddings
│   ├── stage1_train_gated_encoder.py         # 5-seed 4-modality gated encoder & stacking benchmarks
│   ├── stage2_dnt_superlearner_and_kg.py     # 6-cohort DNT evaluation & NeuroMixKG-GATv2-DAG
│   ├── stage3_multiomics_mixture_transfer.py # Full DrugComb multi-omics transfer & LPO/LDO benchmarks
│   └── stage4_ad_screening_and_bundle.py     # AD inventory, 430 screening, PRISMA audit & FP16 export
├── weights/
│   ├── stage1_seed42_fp16.pt ... seed46.pt   # Compact FP16 5-seed Stage 1 checkpoints
│   ├── neuromix_inference_bundle.pt          # Calibrated Layer 2D/3/4/5 inference bundle
│   └── ad_train_fps_packed.npz               # Bit-packed 24,742 training fingerprints for exact AD
├── predict_smiles.py                         # Command-line SMILES screening tool
├── launch_webapp.bat / launch_webapp.sh      # Local web launcher scripts
├── Dockerfile / docker-compose.yml           # CPU-ready containerized deployment
├── DEPLOYMENT.md                             # Cloud / institutional deployment instructions
├── requirements.txt / requirements-app.txt   # Training and runtime dependencies
├── CITATION.cff
└── LICENSE
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements-app.txt
```

### 2. Launch the Interactive SMILES Web Platform
```bash
python app/app.py --host 127.0.0.1 --port 7860
```
Open **http://127.0.0.1:7860** in your browser. (If HuggingFace Hub is slow in your region, set `HF_ENDPOINT=https://hf-mirror.com` before launching; it is enabled by default in `neuromix/predictor.py`.)

### 3. Command-Line Screening
```bash
# Single chemical
python predict_smiles.py --smiles "CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1"

# Binary mixture
python predict_smiles.py \
  --smiles-a "CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1" \
  --smiles-b "CC(C)(c1cc(Br)c(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1"
```

### 4. Docker Deployment
```bash
docker compose up -d --build
```

---

## Scientific Scope & Disclaimers

1. **Organic Chemical Scope:** NeuroMix-DL applies strictly to organic compounds; heavy metals, organometallics, and carbon-free inorganics are automatically rejected by the organic domain guard.
2. **Metabolic Context (±S9):** Layer 3 neural mixture supervision derives from 2D non-metabolizing cell screens. Pro-toxicants requiring CYP1A1 bioactivation (e.g., PAHs) should be evaluated jointly using explicit calibrated `PK/CYP` gates and ±S9 or whole-organism assays.
3. **Non-Causal Reliance:** Six-compartment counterfactual shares reflect internal model reliance under baseline neutralization for hypothesis generation and do not constitute causal experimental proof.

## License & Contact

Released under the [MIT License](LICENSE).  
**Contact:** jianlu (`jianlu6693@gmail.com`)  
**Repository:** https://github.com/jianlu6693-sys/NeuroMix-DL
