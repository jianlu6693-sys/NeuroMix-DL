"""High-level inference API for NeuroMix-DL (Single-Chemical & Binary-Mixture Prediction)."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

# Cross-version NumPy 1.x / 2.x pickle compatibility shim
if "numpy._core" not in sys.modules:
    import numpy.core as _np_core
    sys.modules["numpy._core"] = _np_core
    for _sub in ("multiarray", "_multiarray_umath", "numeric"):
        if hasattr(_np_core, _sub):
            sys.modules[f"numpy._core.{_sub}"] = getattr(_np_core, _sub)

from .model import NeuroMixGatedEncoder, BilinearCrossAttentionMixtureNet
from .featurizer import standardize_smiles, mol_to_features, mol_to_svg

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class NeuroMixPredictor:
    """
    Loads the compact 5-seed prior-odds-calibrated NeuroMix-DL inference bundle and predicts:
      - Single-chemical multi-compartment mechanisms (PK/CYP, BBB/P-gp, Neuro-MIE, Cellular KE),
        calibrated DNT probabilities, and Tanimoto-Mahalanobis Applicability Domain + epistemic SD.
      - Binary-mixture 3-state interaction probabilities (Antagonism / Additivity / Synergy),
        signed Delta_Bliss +/- epistemic SD, PK/BBB gates, pair AD, and 6-compartment
        baseline-neutralized counterfactual model reliance.
    """

    def __init__(self, weights_dir=None, device: str = None):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        if weights_dir is None:
            weights_dir = Path(__file__).resolve().parent.parent / "weights"
        self.weights_dir = Path(weights_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        bundle = torch.load(self.weights_dir / "neuromix_inference_bundle.pt", map_location="cpu", weights_only=False)
        self.s1_meta = bundle["stage1_meta"]
        self.dnt_models = bundle["dnt_models"]
        self.ad_params = bundle["ad_params"]
        self.l3_pack = bundle["layer3"]

        self.upstream_tasks = list(self.s1_meta["upstream_tasks"])
        self.t_to_i = {t: i for i, t in enumerate(self.upstream_tasks)}
        self.rel_idx = np.array(self.s1_meta["rel_idx"], dtype=np.int64)
        self.rel_set = {self.upstream_tasks[i] for i in self.rel_idx}
        self.log_pw = np.array(self.s1_meta["log_pw"], dtype=np.float32)

        self.cb_dim = int(self.s1_meta.get("cb_dim", 0))
        self.mf_dim = int(self.s1_meta.get("mf_dim", 0))
        self._cb_tok = None
        self._cb_mdl = None
        self._mf_tok = None
        self._mf_mdl = None
        self._emb_cache = {}
        self._load_foundation_models()

        # Load 5-seed Stage 1 gated encoder ensemble
        self.s1_models = []
        for sd in self.s1_meta["seeds"]:
            m = NeuroMixGatedEncoder(
                self.s1_meta["tab_dim"], self.s1_meta["node_dim"], self.s1_meta["edge_dim"],
                self.cb_dim, self.mf_dim,
                self.s1_meta["n_2a"], self.s1_meta["n_2b"], self.s1_meta["n_2cn"], self.s1_meta["n_2cc"],
            )
            st = torch.load(self.weights_dir / f"stage1_seed{sd}_fp16.pt", map_location="cpu", weights_only=True)
            st_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in st.items()}
            m.load_state_dict(st_f32)
            m.to(self.device).eval()
            self.s1_models.append(m)

        # Load 5-fold Layer 3 cross-attention ensemble
        self.l3_models = []
        for st in self.l3_pack["states"]:
            m3 = BilinearCrossAttentionMixtureNet(
                self.l3_pack["chem_dim"], self.l3_pack["gate_ctx_dim"], margin=self.l3_pack["margin"]
            )
            st_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in st.items()}
            m3.load_state_dict(st_f32)
            m3.to(self.device).eval()
            self.l3_models.append(m3)

        fp_npz = np.load(self.weights_dir / "ad_train_fps_packed.npz")
        self.train_fp_packed = fp_npz["fp_packed"]
        self.train_fp_pop = fp_npz["fp_popcount"]

        self.comp_groups = {
            "PK_CYP_Metabolism": [self.t_to_i[t] for t in self.s1_meta["tasks_2A"] if t in self.rel_set],
            "BBB_Pgp_Transport": [self.t_to_i[t] for t in self.s1_meta["tasks_2B"] if t in self.rel_set],
            "Neuro_MIE_Receptors_Channels": [self.t_to_i[t] for t in self.s1_meta["tasks_2C_neuro"] if t in self.rel_set],
            "Mitochondria_OxidativeStress": [
                self.t_to_i[t] for t in self.s1_meta["tasks_2C_cell"]
                if t in self.rel_set and any(k in t.lower() for k in ["mmp", "are", "nrf2", "oxidative", "p53", "hse", "apoptosis"])
            ],
            "Neuroimmune_Inflammation": [
                self.t_to_i[t] for t in self.s1_meta["tasks_2C_cell"]
                if t in self.rel_set and any(k in t.lower() for k in ["nfkb", "tnf", "il8", "il1", "il6", "bsk", "lps"])
            ],
            "Thyroid_NuclearReceptor": [
                self.t_to_i[t] for t in self.s1_meta["tasks_2C_cell"]
                if t in self.rel_set and any(k in t.lower() for k in ["tr_", "tpo", "ahr", "pxr", "car", "nr-", "aromatase", "er", "ar", "estradiol"])
            ],
        }
        self.assay_suggestions = {
            "PK_CYP_Metabolism": "Zebrafish 120 hpf Behavior + Neuron/HepG2 +/- S9 Checkerboard (CYP3A/2C)",
            "BBB_Pgp_Transport": "Transwell BBB/P-gp Efflux + Neurite Outgrowth Checkerboard",
            "Neuro_MIE_Receptors_Channels": "Primary Cortical MEA / Ion-Channel & Neuro-Receptor Checkerboard",
            "Mitochondria_OxidativeStress": "JC-1 Mitochondrial MMP / ROS + Zebrafish Locomotor Checkerboard",
            "Neuroimmune_Inflammation": "Microglia-Neuron Co-Culture (NF-kB / TNF-a / IL-1b qPCR)",
            "Thyroid_NuclearReceptor": "TR/AhR Reporter + Zebrafish Developmental Neurobehavior",
        }

    def _load_foundation_models(self):
        from transformers import AutoModel, AutoTokenizer
        if self.cb_dim > 0:
            try:
                self._cb_tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
                self._cb_mdl = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR").to(self.device).eval()
            except Exception as e:
                print(f"[WARN] ChemBERTa-77M-MTR unavailable ({e}); using zero-centered fallback.")
        if self.mf_dim > 0:
            try:
                self._mf_tok = AutoTokenizer.from_pretrained("ibm/MoLFormer-XL-both-10pct", trust_remote_code=True)
                self._mf_mdl = AutoModel.from_pretrained("ibm/MoLFormer-XL-both-10pct", trust_remote_code=True).to(self.device).eval()
            except Exception as e1:
                try:
                    # Fallback to pre-4.53 safetensors revision for PyTorch 2.0 / transformers <4.53 compatibility
                    self._mf_tok = AutoTokenizer.from_pretrained("ibm/MoLFormer-XL-both-10pct", revision="7b12d946c1", trust_remote_code=True)
                    self._mf_mdl = AutoModel.from_pretrained("ibm/MoLFormer-XL-both-10pct", revision="7b12d946c1", trust_remote_code=True).to(self.device).eval()
                except Exception as e2:
                    print(f"[WARN] MoLFormer-XL unavailable ({e1} | fallback: {e2}); using zero-centered fallback.")

    def _foundation_embed(self, iso_smi: str):
        if iso_smi in self._emb_cache:
            return self._emb_cache[iso_smi]

        xcb = np.zeros(self.cb_dim, dtype=np.float32) if self.cb_dim > 0 else None
        xmf = np.zeros(self.mf_dim, dtype=np.float32) if self.mf_dim > 0 else None

        with torch.no_grad():
            if self._cb_mdl is not None:
                enc = self._cb_tok([iso_smi], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
                out = self._cb_mdl(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                raw = ((out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6))[0].cpu().numpy()
                sc = np.where(self.s1_meta["cb_scale"] == 0, 1.0, self.s1_meta["cb_scale"])
                xcb = np.clip((raw - self.s1_meta["cb_mean"]) / sc, -10.0, 10.0).astype(np.float32)
            if self._mf_mdl is not None:
                enc = self._mf_tok([iso_smi], padding=True, truncation=True, max_length=202, return_tensors="pt").to(self.device)
                out = self._mf_mdl(**enc)
                raw = (out.pooler_output[0] if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0][0]).cpu().numpy()
                sc = np.where(self.s1_meta["mf_scale"] == 0, 1.0, self.s1_meta["mf_scale"])
                xmf = np.clip((raw - self.s1_meta["mf_mean"]) / sc, -10.0, 10.0).astype(np.float32)

        parts = [v for v in (xcb, xmf) if v is not None]
        f_cat = np.concatenate(parts).astype(np.float32)
        f_pca = ((f_cat - self.s1_meta["pca_mean"]) @ self.s1_meta["pca_components"].T).astype(np.float32)
        self._emb_cache[iso_smi] = (xcb, xmf, f_pca)
        return xcb, xmf, f_pca

    def _max_tanimoto(self, fp_bits: np.ndarray) -> float:
        q_packed = np.packbits(fp_bits)
        q_pop = float(fp_bits.sum())
        if q_pop == 0:
            return 0.0
        inter = _POPCOUNT_LUT[np.bitwise_and(self.train_fp_packed, q_packed[None, :])].sum(axis=1).astype(np.float32)
        union = self.train_fp_pop + q_pop - inter
        return float(np.divide(inter, np.maximum(union, 1.0)).max())

    def _mahalanobis(self, L_rel: np.ndarray) -> float:
        d = L_rel - self.ad_params["mu_L_rel"]
        val = float(np.dot(d @ self.ad_params["cov_inv_L"], d))
        return float(np.sqrt(max(0.0, val)))

    def _ad_status(self, tan: float, maha: float):
        p95, p99 = self.ad_params["p95_maha"], self.ad_params["p99_maha"]
        if tan >= 0.9999:
            return ("In-Domain (Training-Overlap)" if maha <= p95 else "Borderline (Training-Overlap)", "In-Domain" if maha <= p95 else "Borderline")
        if tan >= 0.40 and maha <= p95:
            return ("In-Domain (Novel Organic)", "In-Domain")
        if tan >= 0.25 and maha <= p99:
            return ("Borderline", "Borderline")
        return ("Out-of-Domain", "Out-of-Domain")

    def _encode_one(self, smiles: str):
        iso_smi, ik27, mol, err = standardize_smiles(smiles)
        if err is not None:
            return None, err
        x_tab, fp_bits, graph, physchem = mol_to_features(mol, self.s1_meta["desc_mean"], self.s1_meta["desc_scale"])
        xcb, xmf, f_pca = self._foundation_embed(iso_smi)

        xt = torch.tensor(x_tab[None, :], device=self.device)
        gb = Batch.from_data_list([graph]).to(self.device)
        cb_t = torch.tensor(xcb[None, :], device=self.device) if xcb is not None else None
        mf_t = torch.tensor(xmf[None, :], device=self.device) if xmf is not None else None

        all_P, all_L = [], []
        with torch.no_grad():
            for mdl in self.s1_models:
                lg, _ = mdl(xt, gb, cb_t, mf_t)
                lc = lg.cpu().numpy()[0] - self.log_pw
                all_L.append(lc)
                all_P.append(1.0 / (1.0 + np.exp(-np.clip(lc, -30.0, 30.0))))
        P_mean = np.mean(all_P, axis=0).astype(np.float32)
        P_std = np.std(all_P, axis=0).astype(np.float32)
        L_mean = np.mean(all_L, axis=0).astype(np.float32)
        tan = self._max_tanimoto(fp_bits)
        maha = self._mahalanobis(L_mean[self.rel_idx])
        ad_detail, ad_tier = self._ad_status(tan, maha)

        return {
            "smiles": iso_smi,
            "inchikey": ik27,
            "svg": mol_to_svg(mol),
            "physchem": physchem,
            "P_mean": P_mean,
            "P_std": P_std,
            "L_mean": L_mean,
            "F_pca": f_pca,
            "max_tanimoto": round(tan, 4),
            "mahalanobis": round(maha, 2),
            "ad_p95": round(self.ad_params["p95_maha"], 2),
            "ad_p99": round(self.ad_params["p99_maha"], 2),
            "ad_status": ad_detail,
            "ad_tier": ad_tier,
        }, None

    def predict_single(self, smiles: str) -> dict:
        enc, err = self._encode_one(smiles)
        if err is not None:
            return {"ok": False, "error": err}

        P, S, L = enc["P_mean"], enc["P_std"], enc["L_mean"]
        L_rel = L[self.rel_idx]

        dnt_out = {}
        dnt_labels = {
            "AO:ZF_Tanguay_ActivityScore": "Zebrafish Developmental Neuroactivity (N=951)",
            "AO:ZF_Tanguay_TouchResponse": "Zebrafish 120 hpf Touch Response (N=944)",
            "KE:MEA_Network_AnyHit": "Primary Cortical MEA Network Activity (N=160)",
            "KE:Cortical_Neurite_Synapse_Loss": "Cortical Neurite & Synapse Loss (N=62)",
        }
        for k, dm in self.dnt_models.items():
            x_sc = (L_rel - dm["mean"]) / np.where(dm["scale"] == 0, 1.0, dm["scale"])
            logit = float(np.dot(x_sc, dm["coef"]) + dm["intercept"] - dm["log_prior_adj"])
            prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))))
            dnt_out[k] = {"label": dnt_labels.get(k, k), "probability": round(prob, 4)}

        def pack_block(task_list, top_n=None):
            items = []
            for t in task_list:
                idx = self.t_to_i[t]
                items.append({
                    "task": t,
                    "prob": round(float(P[idx]), 4),
                    "sd": round(float(S[idx]), 4),
                    "verified": bool(t in self.rel_set),
                })
            if top_n is not None:
                items.sort(key=lambda x: x["prob"], reverse=True)
                items = items[:top_n]
            return items

        return {
            "ok": True,
            "canonical_smiles": enc["smiles"],
            "inchikey": enc["inchikey"],
            "svg": enc["svg"],
            "physchem": enc["physchem"],
            "applicability_domain": {
                "status": enc["ad_status"],
                "tier": enc["ad_tier"],
                "max_tanimoto": enc["max_tanimoto"],
                "mahalanobis_91d": enc["mahalanobis"],
                "mahalanobis_86d": enc["mahalanobis"],
                "p95_threshold": enc["ad_p95"],
                "p99_threshold": enc["ad_p99"],
                "mean_epistemic_sd": round(float(S[self.rel_idx].mean()), 4),
            },
            "dnt_risks": dnt_out,
            "compartments": {
                "layer_2A_pk_cyp": pack_block(self.s1_meta["tasks_2A"]),
                "layer_2B_bbb_pgp": pack_block(self.s1_meta["tasks_2B"]),
                "layer_2C_neuro_mie_top8": pack_block(self.s1_meta["tasks_2C_neuro"], top_n=8),
                "layer_2C_cell_ke_top8": pack_block(self.s1_meta["tasks_2C_cell"], top_n=8),
            },
            "disclaimer": "Predictions represent calibrated multi-compartment model probabilities and non-causal mechanistic reliance, intended for computational screening and hypothesis generation.",
        }

    def _compute_gates(self, Pa: np.ndarray, Pb: np.ndarray):
        terms = []
        for inh, sub in [("PK:CYP2C9_Inh", "PK:CYP2C9_Sub"), ("PK:CYP2D6_Inh", "PK:CYP2D6_Sub"), ("PK:CYP3A4_Inh", "PK:CYP3A4_Sub")]:
            ii, isub = self.t_to_i[inh], self.t_to_i[sub]
            terms.extend([float(Pa[ii] * Pb[isub]), float(Pb[ii] * Pa[isub])])
        icyp = max(terms)
        ipgp, ibbb = self.t_to_i["BBB:Pgp_Inh"], self.t_to_i["BBB:Permeability"]
        ibbb_g = max(float(Pa[ipgp] * (1.0 - Pb[ibbb])), float(Pb[ipgp] * (1.0 - Pa[ibbb])))
        return icyp, ibbb_g

    def _run_layer3(self, Pa, Pb, La, Lb, Fa, Fb):
        icyp, ibbb = self._compute_gates(Pa, Pb)
        ca = np.concatenate([La[self.rel_idx], Fa]).astype(np.float32)
        cb = np.concatenate([Lb[self.rel_idx], Fb]).astype(np.float32)
        gctx = np.zeros(self.l3_pack["gate_ctx_dim"], dtype=np.float32)
        gctx[0], gctx[1] = icyp, ibbb
        gctx[-2] = 1.0
        gctx[-1] = 1.0

        ps, mus = [], []
        with torch.no_grad():
            for mdl, (mean_c, scale_c) in zip(self.l3_models, self.l3_pack["scalers"]):
                safe_s = np.where(scale_c == 0, 1.0, scale_c)
                ca_sc = ((ca - mean_c) / safe_s).astype(np.float32)
                cb_sc = ((cb - mean_c) / safe_s).astype(np.float32)
                lc, mu, _ = mdl(
                    torch.tensor(ca_sc[None, :], device=self.device),
                    torch.tensor(cb_sc[None, :], device=self.device),
                    torch.tensor(gctx[None, :], device=self.device),
                )
                ps.append(F.softmax(lc, dim=-1).cpu().numpy()[0])
                mus.append(float(mu.cpu().numpy()[0]))
        ps = np.array(ps)
        mus = np.array(mus)
        return ps.mean(axis=0), ps.std(axis=0), float(mus.mean()), float(mus.std()), icyp, ibbb

    def predict_mixture(self, smiles_a: str, smiles_b: str) -> dict:
        enc_a, err_a = self._encode_one(smiles_a)
        if err_a is not None:
            return {"ok": False, "error": f"Chemical A: {err_a}"}
        enc_b, err_b = self._encode_one(smiles_b)
        if err_b is not None:
            return {"ok": False, "error": f"Chemical B: {err_b}"}

        Pa, La, Fa = enc_a["P_mean"], enc_a["L_mean"], enc_a["F_pca"]
        Pb, Lb, Fb = enc_b["P_mean"], enc_b["L_mean"], enc_b["F_pca"]
        p_m, p_s, r_m, r_s, icyp, ibbb = self._run_layer3(Pa, Pb, La, Lb, Fa, Fb)

        regimes = ["Antagonistic", "Additive", "Synergistic"]
        pred_reg = regimes[int(np.argmax(p_m))]
        tier_ord = {"In-Domain": 0, "Borderline": 1, "Out-of-Domain": 2}
        inv_tier = {0: "In-Domain", 1: "Borderline", 2: "Out-of-Domain"}
        pair_ad = inv_tier[max(tier_ord[enc_a["ad_tier"]], tier_ord[enc_b["ad_tier"]])]

        # Baseline-neutralized 6-compartment counterfactual model reliance
        mu_L = self.ad_params["mu_L_full"]
        mu_P = self.ad_params["mu_P_full"]
        raw_cf = {}
        for cname, idxs in self.comp_groups.items():
            if not idxs:
                raw_cf[cname] = 0.0
                continue
            La_m, Lb_m = La.copy(), Lb.copy()
            Pa_m, Pb_m = Pa.copy(), Pb.copy()
            La_m[idxs] = mu_L[idxs]
            Lb_m[idxs] = mu_L[idxs]
            Pa_m[idxs] = mu_P[idxs]
            Pb_m[idxs] = mu_P[idxs]
            _, _, r_cf, _, _, _ = self._run_layer3(Pa_m, Pb_m, La_m, Lb_m, Fa, Fb)
            raw_cf[cname] = abs(r_m - r_cf)

        tot = max(sum(raw_cf.values()), 1e-8)
        cf_sorted = sorted(
            [{"compartment": k, "share_pct": round(100.0 * v / tot, 1)} for k, v in raw_cf.items()],
            key=lambda x: x["share_pct"],
            reverse=True,
        )
        dom_comp = cf_sorted[0]["compartment"]

        return {
            "ok": True,
            "chem_a": {
                "smiles": enc_a["smiles"], "inchikey": enc_a["inchikey"], "svg": enc_a["svg"],
                "ad_tier": enc_a["ad_tier"], "ad_status": enc_a["ad_status"],
                "max_tanimoto": enc_a["max_tanimoto"], "mahalanobis": enc_a["mahalanobis"],
            },
            "chem_b": {
                "smiles": enc_b["smiles"], "inchikey": enc_b["inchikey"], "svg": enc_b["svg"],
                "ad_tier": enc_b["ad_tier"], "ad_status": enc_b["ad_status"],
                "max_tanimoto": enc_b["max_tanimoto"], "mahalanobis": enc_b["mahalanobis"],
            },
            "mixture_prediction": {
                "predicted_regime": pred_reg,
                "p_synergy": round(float(p_m[2]), 4),
                "p_additivity": round(float(p_m[1]), 4),
                "p_antagonism": round(float(p_m[0]), 4),
                "signed_delta_bliss": round(r_m, 3),
                "delta_epistemic_sd": round(r_s, 3),
                "cal_pk_cyp_gate": round(icyp, 4),
                "cal_bbb_pgp_gate": round(ibbb, 4),
                "pair_ad_status": pair_ad,
                "min_tanimoto": round(min(enc_a["max_tanimoto"], enc_b["max_tanimoto"]), 4),
                "max_mahalanobis": round(max(enc_a["mahalanobis"], enc_b["mahalanobis"]), 2),
            },
            "counterfactual_reliance": cf_sorted,
            "counterfactual_attribution": cf_sorted,
            "suggested_assay": self.assay_suggestions.get(dom_comp, ""),
            "disclaimer": (
                "Layer 3 neural predictions derive from 2D non-metabolizing glioma screens; "
                "six-compartment counterfactual shares reflect non-causal internal model reliance. "
                "Pro-toxicants requiring CYP1A1 bioactivation (e.g., PAHs) should be evaluated jointly with calibrated PK/CYP gates and +/- S9 assays."
            ),
        }
