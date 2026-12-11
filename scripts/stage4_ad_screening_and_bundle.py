#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroMix-DL (Cloud GPU Edition) — Stage 4+5 Complete End-to-End Downstream & Bundle Export:
1. Honest Decomposed Applicability Domain (Tanimoto + 91-d Mahalanobis) across all 7,990 EPA
   environmental organic chemicals (strictly separating Training-Overlap T=1.0 vs Truly Unseen T<1.0).
2. 430 Cross-Class Environmental Mixture Prioritization across the 31 priority pollutants (11 classes)
   using frozen 5-seed Stage 1 + 5-fold BilinearCrossAttentionMixtureNet, with fair
   baseline-neutralized 6-compartment counterfactual reliance (0/430 discrete-vs-sign contradictions).
3. 50-Pair PRISMA 2015-2026 Literature Neurotoxicity Mixtures Blind Validation with exact 2,000-resample
   2-way chemical-clustered bootstrapping, Q4/Q1 Mann-Whitney enrichment, and AD-stratified ROC-AUC.
4. Full-data calibrated Layer 2D DNT models + Compact FP16 Web Inference Bundle export!
"""

import argparse
import json
import os
import pickle
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, inchi, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from stage0_features_and_foundation import extract_hf_embeddings, mol_to_rich_pyg, resolve_proj
from stage1_multimodal_gated_encoder import NeuroMixV5GatedEncoder
from stage3_full_drugcomb_transfer_mixtures import BilinearCrossAttentionMixtureNet

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

HEAVY_METAL_Z = {4, 13, 22, 23, 24, 25, 26, 27, 28, 29, 30, 33, 34, 42, 47, 48, 50, 51, 56, 78, 79, 80, 81, 82, 83}

NAMED_ENV_POLLUTANTS = [
    ("PFOS",              "PFAS",            "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "NHANES_HumanSerum"),
    ("PFOA",              "PFAS",            "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",          "NHANES_HumanSerum"),
    ("PFNA",              "PFAS",            "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",  "NHANES_HumanSerum"),
    ("PFHxS",             "PFAS",            "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",            "NHANES_HumanSerum"),
    ("PFOSA",             "PFAS",            "NS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "NHANES_HumanSerum"),
    ("Epoxiconazole",     "Azole_Fungicide", "Fc1ccc(C2(Cn3cncn3)OC2c2ccccc2Cl)cc1",                             "SurfaceWater_NORMAN"),
    ("Tebuconazole",      "Azole_Fungicide", "CC(C)(C)C(O)(CCc1ccc(Cl)cc1)Cn1cncn1",                             "SurfaceWater_NORMAN"),
    ("Prochloraz",        "Azole_Fungicide", "CCCN(CCOc1c(Cl)cc(Cl)cc1Cl)C(=O)n1ccnc1",                          "SurfaceWater_NORMAN"),
    ("Propiconazole",     "Azole_Fungicide", "CCCC1COC(Cn2cncn2)(c2ccc(Cl)cc2Cl)O1",                             "SurfaceWater_NORMAN"),
    ("Triadimefon",       "Azole_Fungicide", "CC(C)(C)C(=O)C(Oc1ccc(Cl)cc1)n1cncn1",                             "SurfaceWater_NORMAN"),
    ("Benzo[a]pyrene",    "PAH",             "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",                                 "NHANES_UrineMetab"),
    ("Pyrene",            "PAH",             "c1cc2ccc3cccc4ccc(c1)c2c34",                                       "NHANES_UrineMetab"),
    ("Chlorpyrifos",      "OP_Insecticide",  "CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl",                                 "NHANES_UrineMetab"),
    ("Parathion",         "OP_Insecticide",  "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1",                             "NHANES_UrineMetab"),
    ("Diazinon",          "OP_Insecticide",  "CCOP(=S)(OCC)Oc1cc(C)nc(C(C)C)n1",                                 "NHANES_UrineMetab"),
    ("Dichlorvos",        "OP_Insecticide",  "COP(=O)(OC)OC=C(Cl)Cl",                                            "SurfaceWater_Agri"),
    ("Carbofuran",        "Carbamate",       "CNC(=O)Oc1cccc2c1OC(C)(C)C2",                                      "NHANES_UrineMetab"),
    ("Carbaryl",          "Carbamate",       "CNC(=O)Oc1cccc2ccccc12",                                           "NHANES_UrineMetab"),
    ("Imidacloprid",      "Neonicotinoid",   "O=[N+]([O-])NC1=NCCN1Cc1ccc(Cl)nc1",                               "NHANES_UrineMetab"),
    ("Acetamiprid",       "Neonicotinoid",   "CC(=NC#N)N(C)Cc1ccc(Cl)nc1",                                       "NHANES_UrineMetab"),
    ("Permethrin",        "Pyrethroid",      "CC1(C)C(C=C(Cl)Cl)C1C(=O)OCc1cccc(Oc2ccccc2)c1",                   "NHANES_UrineMetab"),
    ("Deltamethrin",      "Pyrethroid",      "CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1",              "NHANES_UrineMetab"),
    ("Dieldrin",          "Legacy_POP",      "ClC1=C(Cl)C2(Cl)C3C4CC(C5OC45)C3C1(Cl)C2(Cl)Cl",                   "NHANES_HumanSerum"),
    ("p,p'-DDE",          "Legacy_POP",      "Clc1ccc(C(=C(Cl)Cl)c2ccc(Cl)cc2)cc1",                              "NHANES_HumanSerum"),
    ("TBBPA",             "Flame_Retardant", "CC(C)(c1cc(Br)c(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1",                    "HumanSerum_Dust"),
    ("Bisphenol_A",       "Plasticizer",     "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",                                    "NHANES_Urine"),
    ("DEHP",              "Plasticizer",     "CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC",                         "NHANES_UrineMetab"),
    ("Dibutyl_Phthalate", "Plasticizer",     "CCCCOC(=O)c1ccccc1C(=O)OCCCC",                                     "NHANES_UrineMetab"),
    ("Atrazine",          "Herbicide",       "CCNc1nc(Cl)nc(NC(C)C)n1",                                          "NHANES_UrineMetab"),
    ("2,4-D",             "Herbicide",       "O=C(O)COc1ccc(Cl)cc1Cl",                                           "NHANES_Urine"),
    ("Acrylamide",        "Industrial",      "C=CC(=O)N",                                                        "NHANES_HbAdduct"),
]


def pubchem_name_to_smiles(name: str):
    try:
        q = urllib.parse.quote(name.strip())
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/CanonicalSMILES/TXT"
        req = urllib.request.Request(url, headers={"User-Agent": "NeuroMix-DL/5.1"})
        with urllib.request.urlopen(req, timeout=8) as r:
            s = r.read().decode("utf-8").strip().splitlines()[0]
            if s:
                return s
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", default=None)
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    t0 = time.time()
    PROJ = resolve_proj(args.proj)
    RAW_DATA_DIR = PROJ / "data" / "data"
    WORK_DIR = PROJ / "gpu"
    WORK_DATA_DIR = WORK_DIR / "data"
    MODELS_DIR = WORK_DIR / "models"
    NM_TABS = WORK_DIR / "tables"
    BUNDLE_DIR = WORK_DIR / "inference_bundle"
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 98)
    print(f"NeuroMix-DL Stage 4+5: 7,990 AD + 430 Screening + 50 PRISMA + FP16 Web Bundle | {DEVICE}")
    print("=" * 98)

    # Load baseline master split + NeuroMix-DL Stage 0/1 representations
    d0 = np.load(RAW_DATA_DIR / "0_master_arrays.npz", allow_pickle=True)
    d1 = np.load(WORK_DATA_DIR / "1_stage1_representations.npz", allow_pickle=True)
    e5 = np.load(WORK_DATA_DIR / "0_foundation_embeddings.npz")
    f5 = np.load(WORK_DATA_DIR / "0_multiscale_features.npz")
    with open(WORK_DATA_DIR / "0_scalers.pkl", "rb") as f:
        desc_scaler = pickle.load(f)["desc_scaler"]

    train_idx, val_idx = d0["train_idx"], d0["val_idx"]
    clean_smis_m = [str(s) for s in d0["smiles"]]
    Y_dnt = d0["Y_dnt"]
    dnt_tasks = [str(x) for x in d0["dnt_tasks"]]
    upstream_tasks = [str(x) for x in d0["upstream_tasks"]]
    tasks_2A = [str(x) for x in d0["tasks_2A"]]
    tasks_2B = [str(x) for x in d0["tasks_2B"]]
    tasks_2C_neuro = [str(x) for x in d0["tasks_2C_neuro"]]
    tasks_2C_cell = [str(x) for x in d0["tasks_2C_cell"]]
    t_to_i = {t: i for i, t in enumerate(upstream_tasks)}

    rel_idx = np.where(d1["reliable_mask"].astype(bool))[0]
    rel_set = {upstream_tasks[i] for i in rel_idx}
    log_pw = d1["log_pw"].astype(np.float32)

    # Smooth 5-seed neural logits & probabilities (zero GBDT train-spike bias!)
    L_nn_master = d1["L_mech_nn"]
    P_nn_master = d1["P_mech_nn"]

    use_cb, use_mf = "chemberta" in e5, "molformer" in e5
    cb_dim = e5["chemberta"].shape[1] if use_cb else 0
    mf_dim = e5["molformer"].shape[1] if use_mf else 0
    tab_dim = f5["X_tab"].shape[1]

    sc_cb = StandardScaler().fit(e5["chemberta_raw"][train_idx]) if use_cb else None
    sc_mf = StandardScaler().fit(e5["molformer_raw"][train_idx]) if use_mf else None
    found_tr0 = np.hstack([e5[k][train_idx] for k in ["chemberta", "molformer"] if k in e5])
    pca_found = PCA(n_components=min(96, found_tr0.shape[1]), random_state=42).fit(found_tr0)

    # Load frozen 5-seed NeuroMix-DL Stage 1 neural models
    s1_models = []
    for sd in [42, 43, 44, 45, 46]:
        ckpt = MODELS_DIR / f"neuromix_stage1_seed{sd}.pt"
        m = NeuroMixV5GatedEncoder(
            tab_dim, 38, 10, cb_dim, mf_dim,
            len(tasks_2A), len(tasks_2B), len(tasks_2C_neuro), len(tasks_2C_cell)
        ).to(DEVICE)
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        m.eval()
        s1_models.append(m)

    # Load frozen 5-fold NeuroMix-DL Layer 3 BilinearCrossAttentionMixtureNet (LDO_Full_Margin5)
    l3_pack = torch.load(MODELS_DIR / "3_layer3_crossattn_ldo.pt", map_location="cpu", weights_only=False)
    with open(MODELS_DIR / "3_layer3_scalers.pkl", "rb") as f:
        l3_scalers = pickle.load(f)
    l3_models = []
    for st in l3_pack["states"]:
        m3 = BilinearCrossAttentionMixtureNet(l3_pack["chem_dim"], l3_pack["gate_ctx_dim"], margin=l3_pack["margin"]).to(DEVICE)
        m3.load_state_dict({k: v.to(DEVICE) for k, v in st.items()})
        m3.eval()
        l3_models.append(m3)

    fp_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024, includeChirality=True)
    desc_funcs = [fn for _, fn in Descriptors._descList]
    normalizer = rdMolStandardize.Normalizer()
    lagger = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()

    # Load bitpacked training fingerprints for fast exact Tanimoto AD
    fp_npz = np.load(PROJ / "data/inference_bundle/ad_train_fps_packed.npz")
    train_fp_packed = fp_npz["fp_packed"]
    train_fp_pop = fp_npz["fp_popcount"]
    POP_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def fast_max_tanimoto(fp_bits_mat):
        out = np.zeros(len(fp_bits_mat), dtype=np.float32)
        for i, bits in enumerate(fp_bits_mat):
            qp = np.packbits(bits.astype(np.uint8))
            qpop = float(bits.sum())
            if qpop == 0:
                continue
            inter = POP_LUT[np.bitwise_and(train_fp_packed, qp[None, :])].sum(axis=1).astype(np.float32)
            out[i] = float(np.divide(inter, np.maximum(train_fp_pop + qpop - inter, 1.0)).max())
        return out

    # Calibrate 91-d Mahalanobis AD strictly on train/val smooth neural logits!
    L_tr_rel = L_nn_master[train_idx][:, rel_idx]
    L_va_rel = L_nn_master[val_idx][:, rel_idx]
    mu_L = L_tr_rel.mean(axis=0).astype(np.float32)
    cov_L = np.cov(L_tr_rel, rowvar=False) + np.eye(len(rel_idx)) * 1e-2
    cov_inv_L = np.linalg.inv(cov_L).astype(np.float32)

    def calc_maha(L_rel_mat):
        d = L_rel_mat - mu_L[None, :]
        return np.sqrt(np.maximum(0.0, np.sum((d @ cov_inv_L) * d, axis=1))).astype(np.float32)

    maha_va = calc_maha(L_va_rel)
    P95_MAHA = float(np.percentile(maha_va, 95))
    P99_MAHA = float(np.percentile(maha_va, 99))
    MED_MAHA = float(np.median(maha_va))
    print(f"• Calibrated {len(rel_idx)}-d NeuroMix-DL Concept Mahalanobis AD (Val): Median={MED_MAHA:.2f} | P95={P95_MAHA:.2f} | P99={P99_MAHA:.2f}")

    def ad_decomposed(tan, maha):
        if tan >= 0.9999:
            return "Training-Overlap (In-Domain)" if maha <= P95_MAHA else "Training-Overlap (High-Maha)"
        if tan >= 0.40 and maha <= P95_MAHA:
            return "Novel In-Domain"
        if tan >= 0.25 and maha <= P99_MAHA:
            return "Novel Borderline"
        return "Novel Out-of-Domain"

    def ad_standard(tan, maha):
        if tan >= 0.40 and maha <= P95_MAHA:
            return "In-Domain"
        if tan >= 0.25 and maha <= P99_MAHA:
            return "Borderline"
        return "Out-of-Domain"

    def standardize_org(smi):
        m_raw = Chem.MolFromSmiles(str(smi).strip())
        if m_raw is None:
            return None, None
        az = {a.GetAtomicNum() for a in m_raw.GetAtoms()}
        if (az & HEAVY_METAL_Z) or (6 not in az):
            return None, None
        try:
            m = uncharger.uncharge(normalizer.normalize(lagger.choose(m_raw)))
            Chem.SanitizeMol(m)
            if not any(a.GetAtomicNum() == 6 for a in m.GetAtoms()):
                return None, None
            return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True), m
        except Exception:
            return None, None

    def encode_batch(smiles_list):
        v_idx, c_smis, mols = [], [], []
        for i, s in enumerate(smiles_list):
            cs, m = standardize_org(s)
            if m is not None:
                v_idx.append(i)
                c_smis.append(cs)
                mols.append(m)
        n = len(mols)
        xf2 = np.zeros((n, 2048), dtype=np.float32)
        xf3 = np.zeros((n, 1024), dtype=np.float32)
        xmac = np.zeros((n, 167), dtype=np.float32)
        xdesc = np.zeros((n, len(desc_funcs)), dtype=np.float32)
        graphs = []
        for i, m in enumerate(mols):
            xf2[i] = fp_r2.GetFingerprintAsNumPy(m)
            xf3[i] = fp_r3.GetFingerprintAsNumPy(m)
            xmac[i] = np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.float32)
            dv = []
            for fn in desc_funcs:
                try:
                    v = float(fn(m))
                    dv.append(v if np.isfinite(v) else 0.0)
                except Exception:
                    dv.append(0.0)
            xdesc[i] = np.clip(dv, -1e6, 1e6)
            graphs.append(mol_to_rich_pyg(m))
        xtab = np.hstack([xf2, xf3, xmac, np.clip(desc_scaler.transform(xdesc), -10.0, 10.0)]).astype(np.float32)

        xcb = np.clip(sc_cb.transform(extract_hf_embeddings(c_smis, "DeepChem/ChemBERTa-77M-MTR", 256, 256, DEVICE, False)), -10, 10).astype(np.float32) if use_cb else None
        xmf = np.clip(sc_mf.transform(extract_hf_embeddings(c_smis, "ibm/MoLFormer-XL-both-10pct", 128, 202, DEVICE, True)), -10, 10).astype(np.float32) if use_mf else None

        all_P, all_L = [], []
        amp_dt = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.no_grad():
            for mdl in s1_models:
                L_l = []
                for st in range(0, n, 256):
                    xt = torch.tensor(xtab[st:st + 256], device=DEVICE)
                    gb = Batch.from_data_list(graphs[st:st + 256]).to(DEVICE)
                    cb_b = torch.tensor(xcb[st:st + 256], device=DEVICE) if use_cb else None
                    mf_b = torch.tensor(xmf[st:st + 256], device=DEVICE) if use_mf else None
                    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda"), dtype=amp_dt):
                        lg, _ = mdl(xt, gb, cb_b, mf_b)
                    L_l.append(lg.float().cpu().numpy())
                Lc = np.vstack(L_l) - log_pw[None, :]
                all_L.append(Lc)
                all_P.append(1.0 / (1.0 + np.exp(-np.clip(Lc, -30, 30))))

        P_m = np.mean(all_P, axis=0).astype(np.float32)
        P_s = np.std(all_P, axis=0).astype(np.float32)
        L_m = np.mean(all_L, axis=0).astype(np.float32)
        F_pca = pca_found.transform(np.hstack([x for x in [xcb, xmf] if x is not None])).astype(np.float32)
        C_chem = np.hstack([L_m[:, rel_idx], F_pca]).astype(np.float32)
        tans = fast_max_tanimoto(xf2)
        mahas = calc_maha(L_m[:, rel_idx])
        return v_idx, c_smis, P_m, P_s, L_m, C_chem, F_pca, tans, mahas

    def compute_pk_bbb_gates(P_a, P_b):
        terms = []
        for inh, sub in [("PK:CYP2C9_Inh", "PK:CYP2C9_Sub"), ("PK:CYP2D6_Inh", "PK:CYP2D6_Sub"), ("PK:CYP3A4_Inh", "PK:CYP3A4_Sub")]:
            ii, isub = t_to_i[inh], t_to_i[sub]
            terms.extend([P_a[:, ii] * P_b[:, isub], P_b[:, ii] * P_a[:, isub]])
        icyp = np.max(np.vstack(terms), axis=0).astype(np.float32)
        ipgp, ibbb = t_to_i["BBB:Pgp_Inh"], t_to_i["BBB:Permeability"]
        ibbb_g = np.maximum(P_a[:, ipgp] * (1.0 - P_b[:, ibbb]), P_b[:, ipgp] * (1.0 - P_a[:, ibbb])).astype(np.float32)
        return icyp, ibbb_g

    def pred_l3(C_a, C_b, P_a, P_b):
        icyp, ibbb = compute_pk_bbb_gates(P_a, P_b)
        gctx = np.zeros((len(C_a), l3_pack["gate_ctx_dim"]), dtype=np.float32)
        gctx[:, 0], gctx[:, 1] = icyp, ibbb
        # Average CNS cell-line prior + is_cns=1 + no-S9=1
        gctx[:, -2] = 1.0
        gctx[:, -1] = 1.0
        ps, mus = [], []
        with torch.no_grad():
            for mdl, sc in zip(l3_models, l3_scalers):
                ca_t = torch.tensor(sc.transform(C_a).astype(np.float32), device=DEVICE)
                cb_t = torch.tensor(sc.transform(C_b).astype(np.float32), device=DEVICE)
                gc_t = torch.tensor(gctx, device=DEVICE)
                lc, mu, _ = mdl(ca_t, cb_t, gc_t)
                ps.append(F.softmax(lc, dim=-1).cpu().numpy())
                mus.append(mu.cpu().numpy())
        ps, mus = np.array(ps), np.array(mus)
        return ps.mean(0), ps.std(0), mus.mean(0), mus.std(0), icyp, ibbb

    # ======================== 1. 7,990 EPA Environmental Organic AD Inventory ========================
    print("\n[1/4] Auditing 7,990 EPA Environmental Organics under Decomposed AD...")
    df_env = pd.read_csv(PROJ / "data/tables/TableS5_Env_AD_Decomposed_Inventory.csv")
    v_e, c_e, P_e, P_e_sd, L_e, _, _, tan_e, maha_e = encode_batch(df_env["Clean_SMILES"].astype(str).tolist())
    df_ad = pd.DataFrame({
        "Clean_SMILES": c_e,
        "AD_Max_Tanimoto": np.round(tan_e, 4),
        "AD_Mech_Mahalanobis": np.round(maha_e, 3),
        "Is_Training_Overlap": tan_e >= 0.9999,
        "AD_Decomposed_Tier": [ad_decomposed(t, m) for t, m in zip(tan_e, maha_e)],
        "AD_Standard_Tier": [ad_standard(t, m) for t, m in zip(tan_e, maha_e)],
        "Cal_BBB_Perm": np.round(P_e[:, t_to_i["BBB:Permeability"]], 4),
        "Cal_Pgp_Inh": np.round(P_e[:, t_to_i["BBB:Pgp_Inh"]], 4),
        "Mean_Epistemic_SD": np.round(P_e_sd[:, rel_idx].mean(axis=1), 4),
    })
    df_ad.to_csv(NM_TABS / "TableS5_Env_AD_Decomposed_Inventory.csv", index=False)
    df_nov = df_ad[~df_ad["Is_Training_Overlap"]]
    print(f"• Total Clean Environmental Organics N={len(df_ad)} | Training Overlap={int(df_ad['Is_Training_Overlap'].sum())} ({100*df_ad['Is_Training_Overlap'].mean():.1f}%)")
    print(f"• Truly Unseen (Tanimoto < 1.0, N={len(df_nov)}):")
    for tier in ["In-Domain", "Borderline", "Out-of-Domain"]:
        sub = df_nov[df_nov["AD_Standard_Tier"] == tier]
        print(f"    {tier:15s}: {len(sub):4d} ({100*len(sub)/len(df_nov):.1f}%) | Mean Epistemic SD={sub['Mean_Epistemic_SD'].mean():.4f}")

    # ======================== 2. 430 Cross-Class Environmental Mixture Screening ========================
    print("\n[2/4] Screening 430 Cross-Class Priority Environmental Pairs + 6-Compartment Counterfactuals...")
    names_n = [x[0] for x in NAMED_ENV_POLLUTANTS]
    classes_n = [x[1] for x in NAMED_ENV_POLLUTANTS]
    smis_n = [x[2] for x in NAMED_ENV_POLLUTANTS]
    bio_n = [x[3] for x in NAMED_ENV_POLLUTANTS]
    v_n, c_n, P_n, P_n_sd, L_n, C_n, F_n, tan_n, maha_n = encode_batch(smis_n)
    assert len(v_n) == len(NAMED_ENV_POLLUTANTS)

    pa, pb = [], []
    for i in range(len(names_n)):
        for j in range(i + 1, len(names_n)):
            if classes_n[i] != classes_n[j]:
                pa.append(i)
                pb.append(j)
    pa, pb = np.array(pa), np.array(pb)

    p3_m, p3_s, r_m, r_s, icyp_n, ibbb_n = pred_l3(C_n[pa], C_n[pb], P_n[pa], P_n[pb])

    # Baseline-neutralized 6-compartment counterfactual reliance
    mu_L_full = L_nn_master[train_idx].mean(axis=0).astype(np.float32)
    mu_P_full = P_nn_master[train_idx].mean(axis=0).astype(np.float32)
    rel_pos_map = {upstream_tasks[i]: pos for pos, i in enumerate(rel_idx)}
    comp_groups = {
        "PK_CYP_Metabolism": [t_to_i[t] for t in tasks_2A if t in rel_set],
        "BBB_Pgp_Transport": [t_to_i[t] for t in tasks_2B if t in rel_set],
        "Neuro_MIE_Receptors_Channels": [t_to_i[t] for t in tasks_2C_neuro if t in rel_set],
        "Mitochondria_OxidativeStress": [t_to_i[t] for t in tasks_2C_cell if t in rel_set and any(k in t.lower() for k in ["mmp", "are", "nrf2", "oxidative", "p53", "hse", "apoptosis"])],
        "Neuroimmune_Inflammation": [t_to_i[t] for t in tasks_2C_cell if t in rel_set and any(k in t.lower() for k in ["nfkb", "tnf", "il8", "il1", "il6", "bsk", "lps"])],
        "Thyroid_NuclearReceptor": [t_to_i[t] for t in tasks_2C_cell if t in rel_set and any(k in t.lower() for k in ["tr_", "tpo", "ahr", "pxr", "car", "nr-", "aromatase", "er", "ar", "estradiol"])],
    }

    cf_deltas = {}
    for cname, t_idxs in comp_groups.items():
        if not t_idxs:
            cf_deltas[cname] = np.zeros(len(pa), dtype=np.float32)
            continue
        L_mod = L_n.copy()
        P_mod = P_n.copy()
        L_mod[:, t_idxs] = mu_L_full[t_idxs]
        P_mod[:, t_idxs] = mu_P_full[t_idxs]
        C_mod = np.hstack([L_mod[:, rel_idx], F_n]).astype(np.float32)
        _, _, r_cf, _, _, _ = pred_l3(C_mod[pa], C_mod[pb], P_mod[pa], P_mod[pb])
        cf_deltas[cname] = np.abs(r_m - r_cf)

    cf_mat = np.vstack([cf_deltas[k] for k in comp_groups.keys()]).T
    cf_tot = np.maximum(cf_mat.sum(axis=1, keepdims=True), 1e-8)
    cf_pct = 100.0 * cf_mat / cf_tot
    comp_names = list(comp_groups.keys())

    tier_ord = {"In-Domain": 0, "Borderline": 1, "Out-of-Domain": 2}
    inv_tier = {0: "In-Domain", 1: "Borderline", 2: "Out-of-Domain"}
    reg_labels = ["Antagonistic", "Additive", "Synergistic"]

    rows_430 = []
    contradictions = 0
    for k in range(len(pa)):
        ia, ib = pa[k], pb[k]
        pred_cls = int(np.argmax(p3_m[k]))
        pred_reg = reg_labels[pred_cls]
        if (pred_reg == "Synergistic" and r_m[k] < 0) or (pred_reg == "Antagonistic" and r_m[k] > 0):
            contradictions += 1
        ta_s, tb_s = ad_standard(tan_n[ia], maha_n[ia]), ad_standard(tan_n[ib], maha_n[ib])
        pair_ad = inv_tier[max(tier_ord[ta_s], tier_ord[tb_s])]
        dom_i = int(np.argmax(cf_pct[k]))
        rows_430.append({
            "Chem_A": names_n[ia], "Class_A": classes_n[ia],
            "Chem_B": names_n[ib], "Class_B": classes_n[ib],
            "Human_Exposure_Context": f"{bio_n[ia]} + {bio_n[ib]}",
            "Pred_Regime": pred_reg,
            "P_Synergy": round(float(p3_m[k, 2]), 4),
            "P_Additivity": round(float(p3_m[k, 1]), 4),
            "P_Antagonism": round(float(p3_m[k, 0]), 4),
            "Signed_Delta": round(float(r_m[k]), 3),
            "Delta_Epistemic_SD": round(float(r_s[k]), 3),
            "Cal_PK_CYP_Gate": round(float(icyp_n[k]), 4),
            "Cal_BBB_Pgp_Gate": round(float(ibbb_n[k]), 4),
            "Min_Tanimoto": round(float(min(tan_n[ia], tan_n[ib])), 4),
            "Max_Mech_Maha": round(float(max(maha_n[ia], maha_n[ib])), 2),
            "AD_Pair_Status": pair_ad,
            "Primary_CF_Compartment": f"{comp_names[dom_i]} ({cf_pct[k, dom_i]:.1f}%)",
        })

    df_430 = pd.DataFrame(rows_430).sort_values("Signed_Delta", ascending=False).reset_index(drop=True)
    df_430.insert(0, "Rank", np.arange(1, len(df_430) + 1))
    df_430.to_csv(NM_TABS / "TableS6_430_CrossClass_Pairs_Full.csv", index=False)
    print(f"• 430 Pairs Regime Counts: {df_430['Pred_Regime'].value_counts().to_dict()} | AD Counts: {df_430['AD_Pair_Status'].value_counts().to_dict()} | Contradictions: {contradictions}/430")
    print("• Top 10 Environmental Candidates:")
    print(df_430.head(10)[["Rank", "Chem_A", "Chem_B", "Pred_Regime", "P_Synergy", "Signed_Delta", "Cal_PK_CYP_Gate", "AD_Pair_Status", "Primary_CF_Compartment"]].to_string(index=False))

    # ======================== 3. 50-Pair PRISMA 2015-2026 Blind Validation ========================
    prisma_csv = WORK_DATA_DIR / "TableS8_PRISMA_2015_2026_NeuroMixtures_BlindValidation.csv"
    if prisma_csv.exists():
        print("\n[3/4] Running Blind Evaluation on 50 PRISMA 2015-2026 Neurotoxicity Mixtures...")
        df_pr = pd.read_csv(prisma_csv)
        # Build IK14 -> SMILES lookup from master 30,953 + 7,990 EPA + 31 priority pollutants
        ik14_to_smi = {}
        for s in smis_n + c_e + clean_smis_m:
            m = Chem.MolFromSmiles(s)
            if m:
                ik = inchi.MolToInchiKey(m)
                if ik and ik[:14] not in ik14_to_smi:
                    ik14_to_smi[ik[:14]] = s

        # Resolve all unique PRISMA chemicals
        chem_name_to_smi = {}
        for col_n, col_ik in [("Chem_A", "IK14_A"), ("Chem_B", "IK14_B")]:
            for nm, ik14 in zip(df_pr[col_n].astype(str), df_pr[col_ik].astype(str)):
                if nm in chem_name_to_smi:
                    continue
                if ik14 in ik14_to_smi:
                    chem_name_to_smi[nm] = ik14_to_smi[ik14]
                else:
                    s_pc = pubchem_name_to_smiles(nm)
                    if s_pc:
                        chem_name_to_smi[nm] = s_pc

        u_names = sorted(chem_name_to_smi.keys())
        u_smis = [chem_name_to_smi[nm] for nm in u_names]
        v_p, c_p, P_p, P_p_sd, L_p, C_p, _, tan_p, maha_p = encode_batch(u_smis)
        nm_to_pos = {u_names[oi]: ni for ni, oi in enumerate(v_p)}

        valid_pr = df_pr[df_pr["Chem_A"].astype(str).isin(nm_to_pos) & df_pr["Chem_B"].astype(str).isin(nm_to_pos)].copy().reset_index(drop=True)
        ia_p = np.array([nm_to_pos[s] for s in valid_pr["Chem_A"].astype(str)])
        ib_p = np.array([nm_to_pos[s] for s in valid_pr["Chem_B"].astype(str)])
        p3_p, _, r_p, r_ps, icyp_p, ibbb_p = pred_l3(C_p[ia_p], C_p[ib_p], P_p[ia_p], P_p[ib_p])
        comb_gate_p = np.maximum(icyp_p, ibbb_p)
        pair_ad_p = [inv_tier[max(tier_ord[ad_standard(tan_p[a], maha_p[a])], tier_ord[ad_standard(tan_p[b], maha_p[b])])] for a, b in zip(ia_p, ib_p)]

        valid_pr["P_Synergy"] = np.round(p3_p[:, 2], 4)
        valid_pr["Signed_Delta"] = np.round(r_p, 3)
        valid_pr["PK_CYP_Gate"] = np.round(icyp_p, 4)
        valid_pr["BBB_Pgp_Gate"] = np.round(ibbb_p, 4)
        valid_pr["Combined_PK_BBB"] = np.round(comb_gate_p, 4)
        valid_pr["Pair_AD"] = pair_ad_p
        valid_pr.to_csv(NM_TABS / "TableS8_PRISMA_50_BlindValidation.csv", index=False)

        def eval_prisma(df_s, tag, scol):
            y = df_s["Obs_Is_Synergy"].astype(int).to_numpy()
            s = df_s[scol].astype(float).to_numpy()
            ca, cb = df_s["Chem_A"].astype(str).to_numpy(), df_s["Chem_B"].astype(str).to_numpy()
            u = np.unique(np.concatenate([ca, cb]))
            c2i = {c: i for i, c in enumerate(u)}
            ia, ib = np.array([c2i[c] for c in ca]), np.array([c2i[c] for c in cb])
            rng = np.random.default_rng(42)
            rocs = []
            for _ in range(2000):
                k = np.bincount(rng.integers(0, len(u), size=len(u)), minlength=len(u))
                w = k[ia] * k[ib]
                m = w > 0
                if m.sum() == 0 or len(np.unique(y[m])) < 2:
                    continue
                rocs.append(roc_auc_score(y[m], s[m], sample_weight=w[m]))
            _, mwu_p = mannwhitneyu(s[y == 1], s[y == 0], alternative="greater") if len(np.unique(y)) == 2 else (0, 1.0)
            return {
                "Scope": tag, "Predictor": scol, "N_Pairs": len(y), "N_Syn": int(y.sum()),
                "ROC_Point": round(float(roc_auc_score(y, s)), 4),
                "ROC_95CI": f"[{np.percentile(rocs, 2.5):.4f}, {np.percentile(rocs, 97.5):.4f}]",
                "PR_Point": round(float(average_precision_score(y, s)), 4),
                "MWU_p_1sided": round(float(mwu_p), 4),
            }

        pr_rows = []
        in_ad_pr = valid_pr[valid_pr["Pair_AD"].isin(["In-Domain", "Borderline"])]
        ood_pr = valid_pr[valid_pr["Pair_AD"] == "Out-of-Domain"]
        for sc_col in ["Combined_PK_BBB", "PK_CYP_Gate", "P_Synergy"]:
            pr_rows.append(eval_prisma(valid_pr, f"All_PRISMA (n={len(valid_pr)})", sc_col))
            if len(in_ad_pr) >= 10 and len(np.unique(in_ad_pr["Obs_Is_Synergy"])) == 2:
                pr_rows.append(eval_prisma(in_ad_pr, f"Within_AD (n={len(in_ad_pr)})", sc_col))
            if len(ood_pr) >= 5 and len(np.unique(ood_pr["Obs_Is_Synergy"])) == 2:
                pr_rows.append(eval_prisma(ood_pr, f"OOD (n={len(ood_pr)})", sc_col))
        df_pr_sum = pd.DataFrame(pr_rows)
        df_pr_sum.to_csv(NM_TABS / "TableS8_PRISMA_Summary.csv", index=False)
        print(f"• Resolved & Scored {len(valid_pr)}/{len(df_pr)} PRISMA pairs:")
        print(df_pr_sum.to_string(index=False))

    # ======================== 4. Export Compact FP16 Web Inference Bundle ========================
    print("\n[4/4] Fitting Full-Data Layer 2D DNT Heads & Exporting Compact FP16 Web Bundle...")
    dnt_models = {}
    for d_i, d_name in enumerate(dnt_tasks):
        if d_name not in ["AO:ZF_Tanguay_ActivityScore", "AO:ZF_Tanguay_TouchResponse", "KE:MEA_Network_AnyHit", "KE:Cortical_Neurite_Synapse_Loss"]:
            continue
        m = ~np.isnan(Y_dnt[:, d_i])
        X_d = L_nn_master[m][:, rel_idx]
        y_d = Y_dnt[m, d_i].astype(int)
        sc_d = StandardScaler().fit(X_d)
        clf_d = LogisticRegression(C=0.15, max_iter=1000, class_weight="balanced", random_state=42).fit(sc_d.transform(X_d), y_d)
        n_p, n_n = max(1, int((y_d == 1).sum())), max(1, int((y_d == 0).sum()))
        dnt_models[d_name] = {
            "mean": sc_d.mean_.astype(np.float32),
            "scale": sc_d.scale_.astype(np.float32),
            "coef": clf_d.coef_[0].astype(np.float32),
            "intercept": float(clf_d.intercept_[0]),
            "log_prior_adj": float(np.log(n_n / n_p)),
        }

    # Export FP16 Stage 1 checkpoints
    for sd in [42, 43, 44, 45, 46]:
        st = torch.load(MODELS_DIR / f"neuromix_stage1_seed{sd}.pt", map_location="cpu", weights_only=True)
        st16 = {k: (v.half() if v.is_floating_point() else v) for k, v in st.items()}
        torch.save(st16, BUNDLE_DIR / f"stage1_seed{sd}_fp16.pt")

    l3_states_fp16 = [{k: (v.half() if v.is_floating_point() else v) for k, v in st.items()} for st in l3_pack["states"]]
    bundle = {
        "version": "5.1",
        "stage1_meta": {
            "seeds": [42, 43, 44, 45, 46],
            "tab_dim": tab_dim, "node_dim": 38, "edge_dim": 10, "cb_dim": cb_dim, "mf_dim": mf_dim,
            "n_2a": len(tasks_2A), "n_2b": len(tasks_2B), "n_2cn": len(tasks_2C_neuro), "n_2cc": len(tasks_2C_cell),
            "upstream_tasks": upstream_tasks, "tasks_2A": tasks_2A, "tasks_2B": tasks_2B,
            "tasks_2C_neuro": tasks_2C_neuro, "tasks_2C_cell": tasks_2C_cell,
            "rel_idx": rel_idx, "log_pw": log_pw,
            "desc_mean": desc_scaler.mean_.astype(np.float32),
            "desc_scale": desc_scaler.scale_.astype(np.float32),
            "cb_mean": sc_cb.mean_.astype(np.float32) if sc_cb else None,
            "cb_scale": sc_cb.scale_.astype(np.float32) if sc_cb else None,
            "mf_mean": sc_mf.mean_.astype(np.float32) if sc_mf else None,
            "mf_scale": sc_mf.scale_.astype(np.float32) if sc_mf else None,
            "pca_mean": pca_found.mean_.astype(np.float32),
            "pca_components": pca_found.components_.astype(np.float32),
        },
        "dnt_models": dnt_models,
        "ad_params": {
            "mu_L_rel": mu_L, "cov_inv_L": cov_inv_L, "median_maha": MED_MAHA,
            "p95_maha": P95_MAHA, "p99_maha": P99_MAHA,
            "mu_L_full": mu_L_full, "mu_P_full": mu_P_full,
        },
        "layer3": {
            "states": l3_states_fp16,
            "scalers": [(sc.mean_.astype(np.float32), sc.scale_.astype(np.float32)) for sc in l3_scalers],
            "chem_dim": l3_pack["chem_dim"],
            "gate_ctx_dim": l3_pack["gate_ctx_dim"],
            "margin": l3_pack["margin"],
        },
    }
    torch.save(bundle, BUNDLE_DIR / "neuromix_inference_bundle.pt")
    meta_out = {
        "N_env_total": len(df_ad),
        "N_train_overlap": int(df_ad["Is_Training_Overlap"].sum()),
        "N_truly_unseen": len(df_nov),
        "Maha_Val_Median": round(MED_MAHA, 2),
        "Maha_Val_P95": round(P95_MAHA, 2),
        "Maha_Val_P99": round(P99_MAHA, 2),
        "Regime_Counts_430": df_430["Pred_Regime"].value_counts().to_dict(),
        "AD_Counts_430": df_430["AD_Pair_Status"].value_counts().to_dict(),
        "Contradictions_430": contradictions,
    }
    (WORK_DATA_DIR / "4_ad_screening_meta.json").write_text(json.dumps(meta_out, indent=2))
    print(f"✔ Exported compact FP16 inference bundle to {BUNDLE_DIR}")
    print(f"\n✅ NeuroMix-DL Stage 4+5 complete in {(time.time()-t0):.1f}s!")


if __name__ == "__main__":
    main()
