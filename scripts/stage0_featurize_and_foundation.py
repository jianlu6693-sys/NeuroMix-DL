#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroMix-DL — Stage 0:
1. Reuses or rebuilds the exact baseline zero-leakage 30,953-molecule Union-Find dataset split
   (guaranteeing 0 14-char InChIKey leakage, 0 scaffold-group leakage, 0 Cedergreen leakage).
2. Computes richer multi-scale structural features:
   - Morgan FP radius=2 (2048-bit) + Morgan radius=3 (1024-bit) + MACCS keys (167-bit) + 217 2D RDKit descriptors
   - Richer 38-d atom & 10-d bond PyTorch Geometric molecular graphs
3. Extracts GPU-accelerated pretrained Chemical Foundation Model embeddings (with China mirror support):
   - ChemBERTa-2 (DeepChem/ChemBERTa-77M-MTR, 384-d)
   - MoLFormer-XL (ibm/MoLFormer-XL-both-10pct, 768-d)
   Automatically caches embeddings to disk so Stage 1/2/3 reuse them cleanly.

Usage:
    export NEUROMIX_PROJ=/root/autodl-tmp/ToxMix_Project
    export HF_ENDPOINT=https://hf-mirror.com
    python -u stage0_features_and_foundation.py
"""

import argparse
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdFingerprintGenerator, rdPartialCharges
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def resolve_proj(cli_proj=None) -> Path:
    if cli_proj:
        return Path(cli_proj)
    env_p = os.environ.get("NEUROMIX_PROJ", "").strip()
    if env_p:
        return Path(env_p)
    for cand in [
        Path("/root/autodl-tmp/ToxMix_Project"),
        Path("/workspace/ToxMix_Project"),
        Path("/root/ToxMix_Project"),
        Path.cwd(),
    ]:
        if (cand / "data").exists() or (cand / "data").exists():
            return cand
    return Path.cwd()


ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_LIST = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


def mol_to_rich_pyg(mol: Chem.Mol) -> Data:
    """38-d atom features (with Gasteiger charge + ring size flags + chirality) & 10-d bond features."""
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    ring_info = mol.GetRingInfo()
    x_rows = []
    for a in mol.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        z_oh = [1.0 if z == k else 0.0 for k in ATOM_LIST] + [1.0 if z not in ATOM_LIST else 0.0]
        deg = min(a.GetDegree(), 5)
        deg_oh = [1.0 if deg == k else 0.0 for k in range(6)]
        chg = a.GetFormalCharge()
        chg_oh = [1.0 if chg <= -1 else 0.0, 1.0 if chg == 0 else 0.0, 1.0 if chg >= 1 else 0.0]
        hyb = a.GetHybridization()
        hyb_oh = [1.0 if hyb == k else 0.0 for k in HYB_LIST] + [1.0 if hyb not in HYB_LIST else 0.0]

        try:
            g_chg = float(a.GetProp("_GasteigerCharge"))
            if not np.isfinite(g_chg):
                g_chg = 0.0
            g_chg = float(np.clip(g_chg, -2.0, 2.0))
        except Exception:
            g_chg = 0.0

        r3 = float(ring_info.IsAtomInRingOfSize(idx, 3))
        r4 = float(ring_info.IsAtomInRingOfSize(idx, 4))
        r5 = float(ring_info.IsAtomInRingOfSize(idx, 5))
        r6 = float(ring_info.IsAtomInRingOfSize(idx, 6))
        r7 = float(ring_info.IsAtomInRingOfSize(idx, 7))
        extra = [
            float(a.GetIsAromatic()),
            float(a.IsInRing()),
            min(a.GetTotalNumHs(), 4) / 4.0,
            float(a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED),
            float(a.GetChiralTag() == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW),
            a.GetMass() / 100.0,
            g_chg,
            r3, r4, r5, r6, r7,
            min(a.GetTotalValence(), 6) / 6.0,
        ]
        x_rows.append(z_oh + deg_oh + chg_oh + hyb_oh + extra)  # 10+6+3+6+13 = 38

    src, dst, e_rows = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        st = b.GetStereo()
        ef = [1.0 if bt == k else 0.0 for k in BOND_LIST] + [
            float(b.GetIsConjugated()),
            float(b.IsInRing()),
            float(st != Chem.rdchem.BondStereo.STEREONONE),
            float(st == Chem.rdchem.BondStereo.STEREOZ or st == Chem.rdchem.BondStereo.STEREOCIS),
            float(st == Chem.rdchem.BondStereo.STEREOE or st == Chem.rdchem.BondStereo.STEREOTRANS),
            0.0,  # self-loop flag
        ]  # 10-d
        src.extend([u, v])
        dst.extend([v, u])
        e_rows.extend([ef, ef])

    for u in range(mol.GetNumAtoms()):
        src.append(u)
        dst.append(u)
        e_rows.append([0.0] * 9 + [1.0])

    return Data(
        x=torch.tensor(x_rows, dtype=torch.float32),
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        edge_attr=torch.tensor(e_rows, dtype=torch.float32),
    )


def extract_hf_embeddings(smiles_list, model_name: str, batch_size: int = 256, max_len: int = 256,
                          device: torch.device = torch.device("cpu"), trust_remote: bool = False):
    """Extract mean-pooled + CLS molecular embeddings from a pretrained HuggingFace chemical LM."""
    from transformers import AutoModel, AutoTokenizer

    print(f"  -> Loading pretrained chemical foundation model: {model_name} ...")
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    mdl = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote).to(device)
    mdl.eval()

    embs = []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for st in range(0, len(smiles_list), batch_size):
            batch_smis = smiles_list[st:st + batch_size]
            enc = tok(
                batch_smis,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                out = mdl(**enc)
                if hasattr(out, "pooler_output") and out.pooler_output is not None and "molformer" in model_name.lower():
                    vec = out.pooler_output
                else:
                    # Attention-masked mean pooling (more robust than raw CLS for ChemBERTa-2)
                    hidden = out.last_hidden_state
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            embs.append(vec.float().cpu().numpy())
            if (st // batch_size) % 25 == 0 and st > 0:
                print(f"     processed {st}/{len(smiles_list)} molecules...")

    arr = np.vstack(embs).astype(np.float32)
    del mdl, tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  ✔ Extracted {model_name}: shape={arr.shape}")
    return arr


def main():
    ap = argparse.ArgumentParser(description="NeuroMix-DL Stage 0: Multi-Scale Features + Pretrained Chemical LMs")
    ap.add_argument("--proj", default=None, help="Path to ToxMix_Project root directory")
    ap.add_argument("--batch-size", type=int, default=256, help="Batch size for pretrained LM inference")
    ap.add_argument("--skip-molformer", action="store_true", help="Skip MoLFormer-XL if memory/network constrained")
    ap.add_argument("--skip-chemberta", action="store_true", help="Skip ChemBERTa-2")
    ap.add_argument("--force", action="store_true", help="Recompute even if cached NeuroMix-DL artifacts exist")
    args = ap.parse_args()

    # Default to China HuggingFace mirror if not already set (ideal for 优云智算 / AutoDL)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    t0 = time.time()
    PROJ = resolve_proj(args.proj)
    RAW_DATA_DIR = PROJ / "data" / "data"
    WORK_DIR = PROJ / "gpu"
    WORK_DATA_DIR = WORK_DIR / "data"
    MODELS_DIR = WORK_DIR / "models"
    NM_TABS = WORK_DIR / "tables"
    for d in [WORK_DATA_DIR, MODELS_DIR, NM_TABS]:
        d.mkdir(parents=True, exist_ok=True)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 95)
    print(f"NeuroMix-DL Stage 0 | PROJ={PROJ} | Device={DEVICE} | HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}")
    print("=" * 95)

    # 1. Load exact baseline zero-leakage master split (ensuring 100% apple-to-apple zero-leakage comparison!)
    master = RAW_DATA_DIR / "0_master_arrays.npz"
    if not master.exists():
        raise FileNotFoundError(
            f"Missing {master}. Please run baseline Stage 0 first (stage0_build_dataset_and_split.py) "
            f"or set --proj to your ToxMix_Project directory."
        )

    d0 = np.load(master, allow_pickle=True)
    clean_smis = [str(x) for x in d0["smiles"]]
    train_idx = d0["train_idx"]
    val_idx = d0["val_idx"]
    test_idx = d0["test_idx"]
    N_mol = len(clean_smis)
    print(f"• Loaded baseline zero-leakage master split: N={N_mol} | Train={len(train_idx)} Val={len(val_idx)} Test={len(test_idx)}")

    # 2. Compute upgraded multi-scale tabular features (Morgan r=2 2048 + Morgan r=3 1024 + MACCS 167 + 217 2D Desc)
    #    plus richer 38-d atom / 10-d bond PyG molecular graphs
    feat_path = WORK_DATA_DIR / "0_multiscale_features.npz"
    graph_path = WORK_DATA_DIR / "0_rich_pyg_graphs.pt"
    scaler_path = WORK_DATA_DIR / "0_scalers.pkl"

    if args.force or (not feat_path.exists()) or (not graph_path.exists()):
        print("\n[1/3] Computing Multi-Scale Fingerprints (Morgan r2+r3 + MACCS) + 217 2D Desc + Rich 38-d PyG Graphs...")
        fp_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fp_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024, includeChirality=True)
        desc_funcs = [fn for _, fn in Descriptors._descList]

        X_fp2 = np.zeros((N_mol, 2048), dtype=np.float32)
        X_fp3 = np.zeros((N_mol, 1024), dtype=np.float32)
        X_maccs = np.zeros((N_mol, 167), dtype=np.float32)
        X_desc = np.zeros((N_mol, len(desc_funcs)), dtype=np.float32)
        rich_graphs = []

        for i, s in enumerate(clean_smis):
            m = Chem.MolFromSmiles(s)
            X_fp2[i] = fp_r2.GetFingerprintAsNumPy(m)
            X_fp3[i] = fp_r3.GetFingerprintAsNumPy(m)
            X_maccs[i] = np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.float32)
            dv = []
            for fn in desc_funcs:
                try:
                    v = float(fn(m))
                    dv.append(v if np.isfinite(v) else 0.0)
                except Exception:
                    dv.append(0.0)
            X_desc[i] = np.clip(dv, -1e6, 1e6)
            rich_graphs.append(mol_to_rich_pyg(m))
            if (i + 1) % 5000 == 0:
                print(f"  ... featurized {i+1}/{N_mol} molecules ({time.time()-t0:.1f}s)")

        # Fit descriptor StandardScaler STRICTLY on train_idx (zero leakage!)
        desc_scaler = StandardScaler()
        desc_scaler.fit(X_desc[train_idx])
        X_desc_sc = np.clip(desc_scaler.transform(X_desc), -10.0, 10.0).astype(np.float32)
        X_tab = np.hstack([X_fp2, X_fp3, X_maccs, X_desc_sc]).astype(np.float32)

        np.savez_compressed(feat_path, X_tab=X_tab, X_desc_sc=X_desc_sc)
        torch.save(rich_graphs, graph_path)
        with open(scaler_path, "wb") as f:
            pickle.dump({"desc_scaler": desc_scaler, "n_desc": len(desc_funcs)}, f)
        print(f"✔ Saved multi-scale tabular features {X_tab.shape} & {len(rich_graphs)} rich PyG graphs (Node={rich_graphs[0].x.shape[1]}, Edge={rich_graphs[0].edge_attr.shape[1]})")
    else:
        print(f"• Reusing cached {feat_path} and {graph_path}")

    # 3. Extract Pretrained Chemical Foundation Model Embeddings on GPU
    emb_path = WORK_DATA_DIR / "0_foundation_embeddings.npz"
    if args.force or (not emb_path.exists()):
        print("\n[2/3] Extracting GPU Pretrained Chemical Foundation Model Embeddings...")
        emb_dict = {}
        meta_models = []

        if not args.skip_chemberta:
            try:
                cb = extract_hf_embeddings(
                    clean_smis,
                    "DeepChem/ChemBERTa-77M-MTR",
                    batch_size=args.batch_size,
                    max_len=256,
                    device=DEVICE,
                    trust_remote=False,
                )
                # Fit scaler strictly on train_idx
                sc_cb = StandardScaler().fit(cb[train_idx])
                emb_dict["chemberta_raw"] = cb
                emb_dict["chemberta"] = np.clip(sc_cb.transform(cb), -10.0, 10.0).astype(np.float32)
                meta_models.append({"name": "DeepChem/ChemBERTa-77M-MTR", "dim": int(cb.shape[1])})
            except Exception as e:
                print(f"  [WARN] ChemBERTa-77M-MTR extraction failed: {e}")

        if not args.skip_molformer:
            try:
                mf = extract_hf_embeddings(
                    clean_smis,
                    "ibm/MoLFormer-XL-both-10pct",
                    batch_size=max(64, args.batch_size // 2),
                    max_len=202,
                    device=DEVICE,
                    trust_remote=True,
                )
                sc_mf = StandardScaler().fit(mf[train_idx])
                emb_dict["molformer_raw"] = mf
                emb_dict["molformer"] = np.clip(sc_mf.transform(mf), -10.0, 10.0).astype(np.float32)
                meta_models.append({"name": "ibm/MoLFormer-XL-both-10pct", "dim": int(mf.shape[1])})
            except Exception as e:
                print(f"  [WARN] MoLFormer-XL extraction failed: {e}")

        if not emb_dict:
            raise RuntimeError(
                "No pretrained chemical foundation models could be loaded. "
                "Check internet / HF_ENDPOINT=https://hf-mirror.com and transformers installation."
            )

        np.savez_compressed(emb_path, **emb_dict)
        (WORK_DATA_DIR / "0_foundation_meta.json").write_text(json.dumps({"models": meta_models}, indent=2))
        print(f"✔ Saved foundation embeddings to {emb_path}: {[ (k, v.shape) for k, v in emb_dict.items() if not k.endswith('_raw') ]}")
    else:
        print(f"• Reusing cached foundation embeddings: {emb_path}")

    print("\n" + "=" * 95)
    print(f"✅ NeuroMix-DL Stage 0 complete in {(time.time()-t0):.1f}s!")
    print("=" * 95)


if __name__ == "__main__":
    main()
