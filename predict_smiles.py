#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command-line interface for NeuroMix-DL SMILES neurotoxicity prediction."""
import argparse
import json
import pandas as pd
from neuromix import NeuroMixPredictor


def main():
    ap = argparse.ArgumentParser(description="Predict single-chemical or mixture neurotoxicity from SMILES.")
    ap.add_argument("--smiles", help="Single organic chemical SMILES")
    ap.add_argument("--smiles-a", help="Mixture Chemical A SMILES")
    ap.add_argument("--smiles-b", help="Mixture Chemical B SMILES")
    ap.add_argument("--batch-csv", help="Input CSV with a 'SMILES' column (and optional 'Name' column)")
    ap.add_argument("--out", default="neuromix_predictions.csv", help="Output CSV path for batch mode")
    args = ap.parse_args()

    pred = NeuroMixPredictor()

    if args.smiles:
        res = pred.predict_single(args.smiles)
        res.pop("svg", None)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.smiles_a and args.smiles_b:
        res = pred.predict_mixture(args.smiles_a, args.smiles_b)
        if res.get("ok"):
            res["chem_a"].pop("svg", None)
            res["chem_b"].pop("svg", None)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.batch_csv:
        df = pd.read_csv(args.batch_csv)
        smi_col = next(c for c in df.columns if "smi" in c.lower())
        name_col = next((c for c in df.columns if "name" in c.lower() or "id" in c.lower()), None)
        rows = []
        for idx, r in df.iterrows():
            nm = str(r[name_col]) if name_col else f"Mol_{idx+1}"
            res = pred.predict_single(str(r[smi_col]))
            if res["ok"]:
                cyp_max = max(x["prob"] for x in res["compartments"]["layer_2A_pk_cyp"] if x["task"].endswith("_Inh"))
                bbb_p = next(x["prob"] for x in res["compartments"]["layer_2B_bbb_pgp"] if x["task"] == "BBB:Permeability")
                rows.append({
                    "Name": nm,
                    "Canonical_SMILES": res["canonical_smiles"],
                    "InChIKey": res["inchikey"],
                    "AD_Status": res["applicability_domain"]["status"],
                    "Max_Tanimoto": res["applicability_domain"]["max_tanimoto"],
                    "Maha_86d": res["applicability_domain"]["mahalanobis_86d"],
                    "BBB_Permeability": round(bbb_p, 4),
                    "Max_CYP_Inhibition": round(cyp_max, 4),
                    "DNT_ZF_ActivityScore": res["dnt_risks"]["AO:ZF_Tanguay_ActivityScore"]["probability"],
                    "DNT_ZF_TouchResponse": res["dnt_risks"]["AO:ZF_Tanguay_TouchResponse"]["probability"],
                    "DNT_Cortical_MEA": res["dnt_risks"]["KE:MEA_Network_AnyHit"]["probability"],
                    "DNT_Cortical_Neurite": res["dnt_risks"]["KE:Cortical_Neurite_Synapse_Loss"]["probability"],
                    "Mean_Epistemic_SD": res["applicability_domain"]["mean_epistemic_sd"],
                    "Status": "OK",
                })
            else:
                rows.append({"Name": nm, "Canonical_SMILES": str(r[smi_col]), "Status": res["error"]})
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"Saved {len(rows)} predictions to {args.out}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
