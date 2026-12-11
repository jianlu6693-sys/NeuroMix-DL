"""RDKit chemical standardization, organic domain guard, 2D SVG rendering, and multi-scale PyG featurizer."""
import numpy as np
import torch
from torch_geometric.data import Data
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, inchi, rdFingerprintGenerator, rdPartialCharges
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

HEAVY_METAL_Z = {
    4, 13, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    33, 34, 42, 47, 48, 50, 51, 56, 78, 79, 80, 81, 82, 83
}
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

_FP_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_FP_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024, includeChirality=True)
_DESC_FUNCS = [fn for _, fn in Descriptors._descList]
_NORMALIZER = rdMolStandardize.Normalizer()
_LARGER = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()


def standardize_smiles(smiles: str):
    """Apply organic chemical domain guard and stereochemistry-preserving canonicalization."""
    raw = str(smiles).strip()
    if not raw:
        return None, None, None, "Empty SMILES input."
    m_raw = Chem.MolFromSmiles(raw)
    if m_raw is None:
        return None, None, None, f"Invalid SMILES syntax: '{raw}'"
    az = {a.GetAtomicNum() for a in m_raw.GetAtoms()}
    if az & HEAVY_METAL_Z:
        return None, None, None, (
            "Out-of-Domain Chemical Guard: Heavy-metal or organometallic compound detected. "
            "NeuroMix-DL applies exclusively to organic molecules."
        )
    if 6 not in az:
        return None, None, None, (
            "Out-of-Domain Chemical Guard: Carbon-free inorganic compound detected. "
            "NeuroMix-DL applies exclusively to organic molecules."
        )
    try:
        m = _UNCHARGER.uncharge(_NORMALIZER.normalize(_LARGER.choose(m_raw)))
        Chem.SanitizeMol(m)
        if not any(a.GetAtomicNum() == 6 for a in m.GetAtoms()):
            return None, None, None, "No organic carbon backbone remained after desalting."
        iso_smi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        ik27 = inchi.MolToInchiKey(m) or ""
        return iso_smi, ik27, m, None
    except Exception as e:
        return None, None, None, f"Standardization failed: {e}"


def mol_to_svg(mol, width: int = 290, height: int = 190) -> str:
    """Render clean 2D molecular structure as inline SVG."""
    try:
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
    except Exception:
        return ""


def mol_to_features(mol, desc_mean: np.ndarray, desc_scale: np.ndarray):
    """Compute multi-scale fingerprints (Morgan r2+chiral r3+MACCS), 217 Z-scaled 2D descriptors, and 38-d/10-d PyG graph."""
    fp_r2 = _FP_R2.GetFingerprintAsNumPy(mol).astype(np.float32)
    fp_r3 = _FP_R3.GetFingerprintAsNumPy(mol).astype(np.float32)
    fp_maccs = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)
    fp_bits = fp_r2.astype(np.uint8)

    d_vals = []
    for fn in _DESC_FUNCS:
        try:
            v = float(fn(mol))
            d_vals.append(v if np.isfinite(v) else 0.0)
        except Exception:
            d_vals.append(0.0)
    desc_raw = np.clip(np.array(d_vals, dtype=np.float32), -1e6, 1e6)
    safe_scale = np.where(desc_scale == 0, 1.0, desc_scale)
    desc_sc = np.clip((desc_raw - desc_mean) / safe_scale, -10.0, 10.0).astype(np.float32)
    x_tab = np.concatenate([fp_r2, fp_r3, fp_maccs, desc_sc]).astype(np.float32)

    physchem = {
        "MolWt": round(float(Descriptors.MolWt(mol)), 2),
        "MolLogP": round(float(Descriptors.MolLogP(mol)), 2),
        "TPSA": round(float(Descriptors.TPSA(mol)), 2),
        "HBD": int(Descriptors.NumHDonors(mol)),
        "HBA": int(Descriptors.NumHAcceptors(mol)),
        "RotBonds": int(Descriptors.NumRotatableBonds(mol)),
    }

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
            g_chg = float(np.clip(g_chg, -2.0, 2.0)) if np.isfinite(g_chg) else 0.0
        except Exception:
            g_chg = 0.0
        extra = [
            float(a.GetIsAromatic()),
            float(a.IsInRing()),
            min(a.GetTotalNumHs(), 4) / 4.0,
            float(a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED),
            float(a.GetChiralTag() == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW),
            a.GetMass() / 100.0,
            g_chg,
            float(ring_info.IsAtomInRingOfSize(idx, 3)),
            float(ring_info.IsAtomInRingOfSize(idx, 4)),
            float(ring_info.IsAtomInRingOfSize(idx, 5)),
            float(ring_info.IsAtomInRingOfSize(idx, 6)),
            float(ring_info.IsAtomInRingOfSize(idx, 7)),
            min(a.GetTotalValence(), 6) / 6.0,
        ]
        x_rows.append(z_oh + deg_oh + chg_oh + hyb_oh + extra)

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
            0.0,
        ]
        src.extend([u, v])
        dst.extend([v, u])
        e_rows.extend([ef, ef])
    for u in range(mol.GetNumAtoms()):
        src.append(u)
        dst.append(u)
        e_rows.append([0.0] * 9 + [1.0])

    graph = Data(
        x=torch.tensor(x_rows, dtype=torch.float32),
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        edge_attr=torch.tensor(e_rows, dtype=torch.float32),
    )
    return x_tab, fp_bits, graph, physchem
