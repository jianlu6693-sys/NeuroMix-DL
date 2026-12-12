#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroMix-DL: An AI Platform for Developmental Neurotoxicity and Chemical Mixture Screening
Zero extra web-framework dependencies (Python stdlib ThreadingHTTPServer + modern HTML/SVG/JS UI).
Production-ready for cloud server deployment with optional regulatory/ICP filing footer (configurable via --icp / ICP_NUMBER).

Usage:
    python app/app.py --host 0.0.0.0 --port 7860 --icp "ICP-XXXXXXXX-1"
"""

import argparse
import html
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neuromix import NeuroMixPredictor

PREDICTOR = None
ICP_NUMBER = os.environ.get("ICP_NUMBER", "").strip()
PSB_NUMBER = os.environ.get("PSB_NUMBER", "").strip()
PSB_CODE = os.environ.get("PSB_CODE", "").strip()
MAX_BODY_BYTES = 5 * 1024 * 1024
MAX_BATCH_ITEMS = 500

BATCH_TEMPLATE_CSV = (
    "Name,SMILES\n"
    "Deltamethrin,CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1\n"
    "Prochloraz,CCCN(CCOc1c(Cl)cc(Cl)cc1Cl)C(=O)n1ccnc1\n"
    "Chlorpyrifos,CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl\n"
    "Carbofuran,CNC(=O)Oc1cccc2c1OC(C)(C)C2\n"
    "Atrazine,CCNc1nc(Cl)nc(NC(C)C)n1\n"
    "DEHP,CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC\n"
)

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NeuroMix-DL: AI Platform for Developmental Neurotoxicity &amp; Chemical Mixture Screening</title>
<meta name="description" content="NeuroMix-DL is an open-access mechanism-informed deep learning web platform for developmental neurotoxicity (DNT) and chemical mixture interaction screening.">
<style>
  :root {
    --bg: #f4f6fa;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --hero-a: #3b4f6e;
    --hero-b: #243b5a;
    --hero-c: #175c63;
    --primary: #3b5274;
    --primary-dark: #283c59;
    --teal: #0f766e;
    --amber: #d97706;
    --red: #b91c1c;
    --blue: #1e40af;
    --radius: 14px;
    --shadow: 0 3px 14px rgba(15, 23, 42, 0.06);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
  }
  .page {
    max-width: 1180px;
    margin: 22px auto 36px;
    padding: 0 18px;
  }

  /* HERO BANNER (Academic Platform Header) */
  .hero {
    background: linear-gradient(125deg, var(--hero-a) 0%, var(--hero-b) 58%, var(--hero-c) 100%);
    color: #ffffff;
    border-radius: 22px;
    padding: 28px 34px;
    box-shadow: 0 8px 26px rgba(20, 35, 60, 0.16);
    display: grid;
    grid-template-columns: 1fr 226px;
    gap: 24px;
    align-items: center;
    margin-bottom: 20px;
  }
  @media (max-width: 860px) {
    .hero { grid-template-columns: 1fr; padding: 24px 22px; }
    .hero-emblem { display: none; }
  }
  .hero h1 {
    margin: 0 0 12px;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.3px;
    line-height: 1.25;
  }
  .hero p {
    margin: 0 0 8px;
    font-size: 13.8px;
    color: #e6eef8;
    line-height: 1.62;
  }
  .hero-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
  }
  .hero-pill {
    background: rgba(255, 255, 255, 0.13);
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 11.8px;
    font-weight: 600;
    color: #f8fafc;
  }
  .hero-emblem {
    display: flex;
    justify-content: center;
    align-items: center;
  }

  /* CARDS & MODE TABS */
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 22px 24px;
    margin-bottom: 18px;
    box-shadow: var(--shadow);
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
  }
  .card-title {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    color: var(--ink);
  }
  .template-link {
    font-size: 13.5px;
    font-weight: 600;
    color: #2b5797;
    text-decoration: underline;
    cursor: pointer;
  }
  .template-link:hover { color: #1d4e89; }
  .hint-line {
    font-size: 12.8px;
    color: var(--muted);
    margin: 0 0 14px;
  }

  .tabs {
    display: flex;
    gap: 10px;
    margin-bottom: 16px;
    flex-wrap: wrap;
  }
  .tab-btn {
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #334155;
    padding: 9px 18px;
    border-radius: 10px;
    font-weight: 600;
    cursor: pointer;
    font-size: 13.8px;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { background: #f1f5f9; border-color: #94a3b8; }
  .tab-btn.active {
    background: var(--primary);
    color: #ffffff;
    border-color: var(--primary);
    box-shadow: 0 2px 8px rgba(59, 82, 116, 0.25);
  }

  .panel { display: none; }
  .panel.active { display: block; }

  label {
    display: block;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 6px;
    color: #334155;
  }
  .input-inline {
    display: flex;
    gap: 10px;
    align-items: stretch;
  }
  @media (max-width: 720px) {
    .input-inline { flex-direction: column; }
  }
  input[type=text], textarea {
    width: 100%;
    padding: 11px 14px;
    border: 1px solid #cbd5e1;
    border-radius: 9px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13.2px;
    background: #ffffff;
    color: var(--ink);
    transition: border-color 0.15s;
  }
  input[type=text]:focus, textarea:focus {
    outline: none;
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(59, 82, 116, 0.12);
  }
  textarea { min-height: 126px; resize: vertical; }

  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 820px) { .row2 { grid-template-columns: 1fr; } }

  .btn {
    background: var(--primary);
    color: #ffffff;
    border: none;
    padding: 10px 22px;
    border-radius: 9px;
    font-weight: 600;
    cursor: pointer;
    font-size: 13.8px;
    white-space: nowrap;
    transition: background 0.15s;
  }
  .btn:hover { background: var(--primary-dark); }
  .btn.teal { background: var(--teal); }
  .btn.teal:hover { background: #0c5f58; }
  .btn.secondary { background: #e2e8f0; color: #1e293b; }
  .btn.secondary:hover { background: #cbd5e1; }

  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 11px 0 14px; }
  .chip {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 12px;
    cursor: pointer;
    color: #334155;
    transition: all 0.12s;
  }
  .chip:hover { background: #e0f2fe; border-color: #0284c7; color: #0369a1; }

  /* RESULT SUMMARY TABLE (DART-Style Crisp Header Table) */
  .res-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin: 10px 0 16px;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    overflow: hidden;
  }
  .res-table th {
    background: #53647f;
    color: #ffffff;
    font-weight: 600;
    text-align: center;
    padding: 11px 10px;
    border-right: 1px solid rgba(255, 255, 255, 0.22);
    font-size: 12.6px;
  }
  .res-table th:last-child { border-right: none; }
  .res-table td {
    text-align: center;
    padding: 11px 10px;
    border-top: 1px solid #e2e8f0;
    border-right: 1px solid #e2e8f0;
    background: #ffffff;
  }
  .res-table td:first-child {
    font-weight: 700;
    background: #f8fafc;
    color: #1e293b;
  }
  .res-table td:last-child { border-right: none; }

  .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11.8px; font-weight: 700; }
  .b-green { background: #dcfce7; color: #166534; }
  .b-amber { background: #fef3c7; color: #92400e; }
  .b-red { background: #fee2e2; color: #991b1b; }
  .b-blue { background: #dbeafe; color: #1e40af; }

  .grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 14px 0; }
  @media (max-width: 900px) { .grid4 { grid-template-columns: repeat(2, 1fr); } }
  .metric { background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; }
  .metric .k { font-size: 11.5px; color: var(--muted); font-weight: 600; }
  .metric .v { font-size: 19px; font-weight: 800; margin-top: 4px; color: var(--ink); }

  .bar-row { display: grid; grid-template-columns: 225px 1fr 94px; align-items: center; gap: 10px; margin: 7px 0; font-size: 12.4px; }
  .bar-bg { background: #e2e8f0; height: 10px; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; }

  .tri-bar {
    display: flex;
    height: 28px;
    border-radius: 8px;
    overflow: hidden;
    margin: 12px 0;
    font-size: 12px;
    font-weight: 700;
    color: #ffffff;
    text-align: center;
    line-height: 28px;
  }
  .svg-box {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px;
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 195px;
  }
  .err { background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; padding: 12px 15px; border-radius: 9px; font-size: 13.5px; }
  .note { background: #f8fafc; border-left: 3px solid var(--primary); padding: 10px 14px; font-size: 12.5px; color: #475569; margin-top: 14px; border-radius: 4px; }

  .batch-table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 10px; }
  .batch-table th, .batch-table td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; }
  .batch-table th { background: #53647f; color: #ffffff; font-weight: 600; }

  /* ACADEMIC & ICP-READY FOOTER */
  footer.site-footer {
    background: #eef1f6;
    border: 1px solid #dde3ec;
    border-radius: 14px;
    padding: 20px 26px;
    text-align: center;
    color: #475569;
    font-size: 12.6px;
    line-height: 1.7;
    margin-top: 24px;
  }
  footer.site-footer p { margin: 4px 0; }
  footer.site-footer .copyright { color: #64748b; margin-top: 8px; }
  footer.site-footer .icp-row {
    margin-top: 8px;
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 18px;
    flex-wrap: wrap;
  }
  footer.site-footer .icp-link {
    color: #1d4e89;
    text-decoration: underline;
    font-weight: 600;
    font-size: 12.8px;
  }
  footer.site-footer .icp-link:hover { color: #0f3666; }
</style>
</head>
<body>
<div class="page">

  <!-- HERO INTRODUCTION BANNER -->
  <section class="hero">
    <div>
      <h1>NeuroMix-DL: An AI Platform for Developmental Neurotoxicity and Chemical Mixture Screening</h1>
      <p><strong>NeuroMix-DL</strong> is an open-access predictive server that simultaneously forecasts single-chemical developmental neurotoxicity (DNT) across multi-compartment physiology and three-state binary chemical mixture interactions (Antagonism, Additivity, and Synergy).</p>
      <p>The platform integrates a 5-seed prior-odds-calibrated four-modality gated encoder (multi-scale Morgan/MACCS fingerprints, 2D physicochemical descriptors, 5-layer GINEConv with virtual node and jumping knowledge, and pretrained chemical foundation models ChemBERTa-2 and MoLFormer-XL) with 91 validation-verified mechanistic concepts anchored to an acyclic neurotoxicity knowledge graph (<strong>NeuroMixKG</strong>)—spanning Hepatic CYP450 Metabolism, Blood–Brain Barrier / P-gp Transport, Neurotransmitter MIEs, Cellular Key Events, and Organismal DNT Endpoints.</p>
      <p>By embedding Tanimoto–Mahalanobis applicability-domain diagnostics, 5-seed epistemic uncertainty, symmetric multi-head cross-attention mixture modeling, and baseline-neutralized 6-compartment counterfactual reliance, NeuroMix-DL delivers transparent, endpoint-resolved hazard profiles to support NAMs screening and hypothesis generation.</p>
      <div class="hero-stats">
        <span class="hero-pill">30,953 Chiral Organics</span>
        <span class="hero-pill">91 Verified Mechanistic Concepts</span>
        <span class="hero-pill">NeuroMixKG (236 Entities · 407 KERs)</span>
        <span class="hero-pill">4-Modality Gated Cross-Attention</span>
      </div>
    </div>
    <div class="hero-emblem" aria-label="NeuroMix-DL Six-Compartment Schematic">
      <svg viewBox="0 0 220 220" width="212" height="212" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <radialGradient id="nmCore" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#ffffff"/>
            <stop offset="100%" stop-color="#e2edf8"/>
          </radialGradient>
        </defs>
        <!-- Outer circular ring split into 6 physiological sectors -->
        <circle cx="110" cy="110" r="102" fill="#f8fafc" stroke="#cbd5e1" stroke-width="2.5"/>
        <path d="M110,110 L110,8 A102,102 0 0,1 198.3,59 Z" fill="#fef3c7" opacity="0.92"/>
        <path d="M110,110 L198.3,59 A102,102 0 0,1 198.3,161 Z" fill="#fee2e2" opacity="0.88"/>
        <path d="M110,110 L198.3,161 A102,102 0 0,1 110,212 Z" fill="#ccfbf1" opacity="0.92"/>
        <path d="M110,110 L110,212 A102,102 0 0,1 21.7,161 Z" fill="#ede9fe" opacity="0.92"/>
        <path d="M110,110 L21.7,161 A102,102 0 0,1 21.7,59 Z" fill="#fce7f3" opacity="0.88"/>
        <path d="M110,110 L21.7,59 A102,102 0 0,1 110,8 Z" fill="#dbeafe" opacity="0.92"/>
        <!-- Sector dividers -->
        <g stroke="#ffffff" stroke-width="2.2">
          <line x1="110" y1="110" x2="110" y2="8"/>
          <line x1="110" y1="110" x2="198.3" y2="59"/>
          <line x1="110" y1="110" x2="198.3" y2="161"/>
          <line x1="110" y1="110" x2="110" y2="212"/>
          <line x1="110" y1="110" x2="21.7" y2="161"/>
          <line x1="110" y1="110" x2="21.7" y2="59"/>
        </g>
        <!-- Outer crisp border -->
        <circle cx="110" cy="110" r="102" fill="none" stroke="#94a3b8" stroke-width="1.6"/>
        <!-- Sector labels -->
        <g font-family="sans-serif" font-size="9.2" font-weight="700" fill="#1e293b" text-anchor="middle">
          <text x="148" y="45">PK / CYP</text>
          <text x="148" y="57" font-size="8.0" fill="#92400e">Metabolism</text>

          <text x="174" y="106">BBB / P-gp</text>
          <text x="174" y="118" font-size="8.0" fill="#991b1b">Transport</text>

          <text x="148" y="168">Neuro-MIE</text>
          <text x="148" y="180" font-size="8.0" fill="#0f766e">Receptors</text>

          <text x="72" y="168">Mito / ROS</text>
          <text x="72" y="180" font-size="8.0" fill="#6d28d9">Cell Stress</text>

          <text x="46" y="106">Neuro-</text>
          <text x="46" y="118" font-size="8.0" fill="#9d174d">immune</text>

          <text x="72" y="45">Thyroid</text>
          <text x="72" y="57" font-size="8.0" fill="#1e40af">&amp; Nuclear Rec.</text>
        </g>
        <!-- Central NeuroMix-DL Core -->
        <circle cx="110" cy="110" r="39" fill="url(#nmCore)" stroke="#1e3a5f" stroke-width="2.4"/>
        <text x="110" y="102" font-family="sans-serif" font-size="10.2" font-weight="800" fill="#0f172a" text-anchor="middle">NeuroMix-DL</text>
        <text x="110" y="115" font-family="sans-serif" font-size="8.2" font-weight="700" fill="#0f766e" text-anchor="middle">DNT &amp; 3-State</text>
        <text x="110" y="126" font-family="sans-serif" font-size="7.8" font-weight="600" fill="#475569" text-anchor="middle">Mixture Core</text>
      </svg>
    </div>
  </section>

  <!-- MODE SELECTOR TABS -->
  <div class="tabs">
    <button class="tab-btn active" id="tabbtn-single" onclick="switchTab('single', this)">1. Single-Chemical Neurotoxicity</button>
    <button class="tab-btn" id="tabbtn-mixture" onclick="switchTab('mixture', this)">2. Binary Mixture (3-State Interaction)</button>
    <button class="tab-btn" id="tabbtn-batch" onclick="switchTab('batch', this)">3. Batch SMILES Screening (CSV)</button>
  </div>

  <!-- TAB 1: SINGLE CHEMICAL -->
  <div id="tab-single" class="panel active">
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Input SMILES to predict Single-Chemical Neurotoxicity &amp; DNT:</h2>
        <a class="template-link" href="api/template.csv" download="NeuroMix_DL_Batch_Template.csv">Download Batch Template.csv</a>
      </div>
      <p class="hint-line">&bull; Single prediction &rarr; Enter SMILES and click <strong>"Predict"</strong>; Batch prediction &rarr; Click <strong>"Upload CSV &amp; Predict"</strong> or switch to Tab 3.</p>
      <label for="smi-single">Organic Chemical SMILES :</label>
      <div class="input-inline">
        <input id="smi-single" type="text" value="CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1" placeholder="e.g. CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl">
        <button class="btn" onclick="runSingle()">Predict</button>
        <button class="btn secondary" onclick="document.getElementById('quick-csv-upload').click()">Upload CSV &amp; Predict</button>
        <input id="quick-csv-upload" type="file" accept=".csv,.txt" style="display:none;" onchange="handleCSVFile(event)">
      </div>
      <div class="chips">
        <span class="chip" onclick="setSingle('CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1')">Deltamethrin</span>
        <span class="chip" onclick="setSingle('CCCN(CCOc1c(Cl)cc(Cl)cc1Cl)C(=O)n1ccnc1')">Prochloraz</span>
        <span class="chip" onclick="setSingle('CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl')">Chlorpyrifos</span>
        <span class="chip" onclick="setSingle('CNC(=O)Oc1cccc2c1OC(C)(C)C2')">Carbofuran</span>
        <span class="chip" onclick="setSingle('O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')">PFOS</span>
        <span class="chip" onclick="setSingle('CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC')">DEHP</span>
      </div>
    </div>
    <div id="out-single">
      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Prediction Results:</h2>
        <table class="res-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Zebrafish Neuroactivity<br><span style="font-weight:400;font-size:11px;">(N = 951)</span></th>
              <th>Zebrafish Touch Response<br><span style="font-weight:400;font-size:11px;">(N = 944)</span></th>
              <th>Cortical MEA Network<br><span style="font-weight:400;font-size:11px;">(N = 160)</span></th>
              <th>Cortical Neurite / Synapse<br><span style="font-weight:400;font-size:11px;">(N = 62)</span></th>
              <th>Applicability Domain</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Risk Call</td><td colspan="5" style="color:#64748b;">Enter an organic SMILES above or select a quick exemplar and click <b>Predict</b>.</td></tr>
            <tr><td>Probability Score</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 2: BINARY MIXTURE -->
  <div id="tab-mixture" class="panel">
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Input Binary Chemical Pair (SMILES A &amp; B) to predict 3-State Mixture Interaction:</h2>
      </div>
      <p class="hint-line">&bull; Evaluates Gaussian-coupled Antagonism / Additivity / Synergy probabilities, signed &Delta;<sub>Bliss</sub> &plusmn; epistemic SD, calibrated PK/CYP &amp; BBB/P-gp gates, Pair AD status, and 6-compartment counterfactual reliance.</p>
      <div class="row2">
        <div>
          <label for="smi-a">Chemical A SMILES :</label>
          <input id="smi-a" type="text" value="CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1">
        </div>
        <div>
          <label for="smi-b">Chemical B SMILES :</label>
          <input id="smi-b" type="text" value="CC(C)(c1cc(Br)c(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1">
        </div>
      </div>
      <div class="chips">
        <span class="chip" onclick="setMix('CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1','CC(C)(c1cc(Br)c(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1')">Deltamethrin + TBBPA (In-Domain Syn)</span>
        <span class="chip" onclick="setMix('O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F','Clc1ccc(C(=C(Cl)Cl)c2ccc(Cl)cc2)cc1')">PFOS + p,p'-DDE (Borderline Syn)</span>
        <span class="chip" onclick="setMix('CC1(C)C(C=C(Cl)Cl)C1C(=O)OCc1cccc(Oc2ccccc2)c1','CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC')">Permethrin + DEHP (In-Domain Syn)</span>
        <span class="chip" onclick="setMix('O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F','O=C(O)COc1ccc(Cl)cc1Cl')">PFOS + 2,4-D (In-Domain Antag)</span>
      </div>
      <button class="btn" onclick="runMixture()">Predict Mixture Interaction &amp; Attribution</button>
    </div>
    <div id="out-mixture">
      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Mixture Prediction Results:</h2>
        <table class="res-table">
          <thead>
            <tr>
              <th>Predicted Regime</th>
              <th>P(Synergy)</th>
              <th>P(Additivity)</th>
              <th>P(Antagonism)</th>
              <th>Signed &Delta;<sub>Bliss</sub> (&plusmn; SD)</th>
              <th>Cal. PK/CYP Gate</th>
              <th>Pair AD Status</th>
            </tr>
          </thead>
          <tbody>
            <tr><td colspan="7" style="color:#64748b;font-weight:400;">Enter SMILES A and B above or select an exemplar pair to run 5-seed calibrated mixture prediction.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 3: BATCH SCREENING -->
  <div id="tab-batch" class="panel">
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Batch SMILES Screening (Up to 500 Organic Chemicals per Run):</h2>
        <a class="template-link" href="api/template.csv" download="NeuroMix_DL_Batch_Template.csv">Download Batch Template.csv</a>
      </div>
      <p class="hint-line">&bull; Upload a CSV file (<code>Name,SMILES</code> or <code>SMILES</code>) or paste one chemical per line below.</p>
      <label for="smi-batch">Chemical List (<code>Name,SMILES</code> or plain <code>SMILES</code>) :</label>
      <textarea id="smi-batch">Deltamethrin,CC1(C)C(C=C(Br)Br)C1C(=O)OC(C#N)c1cccc(Oc2ccccc2)c1
Prochloraz,CCCN(CCOc1c(Cl)cc(Cl)cc1Cl)C(=O)n1ccnc1
Carbofuran,CNC(=O)Oc1cccc2c1OC(C)(C)C2
Atrazine,CCNc1nc(Cl)nc(NC(C)C)n1
DEHP,CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC</textarea>
      <div style="margin-top:12px; display:flex; gap:10px; flex-wrap:wrap;">
        <button class="btn" onclick="runBatch()">Run Batch Screening</button>
        <button class="btn secondary" onclick="document.getElementById('batch-csv-upload').click()">Upload CSV File</button>
        <input id="batch-csv-upload" type="file" accept=".csv,.txt" style="display:none;" onchange="handleCSVFile(event)">
        <button class="btn teal" id="btn-dl-csv" style="display:none;" onclick="downloadBatchCSV()">Download CSV Report</button>
      </div>
    </div>
    <div id="out-batch"></div>
  </div>

  <!-- ACADEMIC & ICP FILING FOOTER -->
  <footer class="site-footer">
    <p><strong>NeuroMix-DL</strong> is designed for regulatory New Approach Methodologies (NAMs) screening, environmental hazard prioritization, and hypothesis generation in mechanistic neurotoxicology. Predictions represent 5-seed calibrated model probabilities and non-causal reliance and should be interpreted alongside experimental dose–response and metabolic-context data.</p>
    <p class="copyright">Copyright &copy; 2026 Tongjian Cai Lab, Department of Disease Prevention and Control, Daping Hospital, State Key Laboratory of Trauma and Chemical Poisoning, Chongqing 400042, China. All rights reserved.</p>
    <p class="copyright">State Key Laboratory of Trauma and Chemical Poisoning, Daping Hospital &nbsp;|&nbsp; Contact: jianlu (<a href="mailto:jianlu6693@gmail.com" style="color:#475569;">jianlu6693@gmail.com</a>)</p>
    __ICP_BLOCK__
  </footer>

</div>

<script>
let LAST_BATCH_ROWS = [];

function switchTab(id, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}

function setSingle(s) {
  document.getElementById('smi-single').value = s;
  runSingle();
}

function setMix(a, b) {
  document.getElementById('smi-a').value = a;
  document.getElementById('smi-b').value = b;
  runMixture();
}

function handleCSVFile(evt) {
  const file = evt.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function(e) {
    const rawLines = String(e.target.result || '').split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    const cleaned = rawLines.filter((line, idx) => {
      if (idx === 0 && /smiles/i.test(line)) return false;
      return true;
    });
    document.getElementById('smi-batch').value = cleaned.join('\n');
    switchTab('batch', document.getElementById('tabbtn-batch'));
    runBatch();
  };
  reader.readAsText(file);
  evt.target.value = '';
}

function adBadge(tier, text) {
  const cls = tier === 'In-Domain' ? 'b-green' : (tier === 'Borderline' ? 'b-amber' : 'b-red');
  return `<span class="badge ${cls}">${text || tier}</span>`;
}

function riskBadge(p) {
  if (p >= 0.7) return '<span class="badge b-red">High Risk</span>';
  if (p >= 0.4) return '<span class="badge b-amber">Moderate</span>';
  return '<span class="badge b-green">Low Risk</span>';
}

function barColor(p) { return p >= 0.7 ? '#b91c1c' : (p >= 0.4 ? '#d97706' : '#0f766e'); }

function renderBars(items) {
  return items.map(it => `
    <div class="bar-row">
      <div title="${it.task}" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${it.task}</div>
      <div class="bar-bg"><div class="bar-fill" style="width:${(it.prob*100).toFixed(1)}%;background:${barColor(it.prob)}"></div></div>
      <div style="text-align:right;font-family:monospace;"><b>${(it.prob*100).toFixed(1)}%</b> &plusmn;${(it.sd*100).toFixed(1)}</div>
    </div>`).join('');
}

async function runSingle() {
  const out = document.getElementById('out-single');
  out.innerHTML = '<div class="card">Running 5-seed calibrated multimodal graph inference...</div>';
  const smi = document.getElementById('smi-single').value;
  try {
    const res = await fetch('api/predict_single', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({smiles: smi})
    });
    const d = await res.json();
    if (!d.ok) { out.innerHTML = `<div class="err">${d.error}</div>`; return; }
    const ad = d.applicability_domain;
    const dntKeys = [
      'AO:ZF_Tanguay_ActivityScore',
      'AO:ZF_Tanguay_TouchResponse',
      'KE:MEA_Network_AnyHit',
      'KE:Cortical_Neurite_Synapse_Loss'
    ];
    const dntRiskCells = dntKeys.map(k => `<td>${riskBadge(d.dnt_risks[k].probability)}</td>`).join('');
    const dntProbCells = dntKeys.map(k => {
      const p = d.dnt_risks[k].probability;
      return `<td style="font-family:monospace;font-weight:700;color:${barColor(p)};">${(p*100).toFixed(1)}%</td>`;
    }).join('');

    out.innerHTML = `
      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Prediction Results:</h2>
        <table class="res-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Zebrafish Neuroactivity<br><span style="font-weight:400;font-size:11px;">(N = 951)</span></th>
              <th>Zebrafish Touch Response<br><span style="font-weight:400;font-size:11px;">(N = 944)</span></th>
              <th>Cortical MEA Network<br><span style="font-weight:400;font-size:11px;">(N = 160)</span></th>
              <th>Cortical Neurite / Synapse<br><span style="font-weight:400;font-size:11px;">(N = 62)</span></th>
              <th>Applicability Domain</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Risk Call</td>${dntRiskCells}<td>${adBadge(ad.tier, ad.status)}</td></tr>
            <tr><td>Probability Score</td>${dntProbCells}<td style="font-family:monospace;">Tan=${ad.max_tanimoto} | SD=${ad.mean_epistemic_sd}</td></tr>
          </tbody>
        </table>

        <div class="row2" style="margin-top:14px;">
          <div>
            <div style="margin-bottom:8px;">
              ${adBadge(ad.tier, ad.status)}
              <span class="badge b-blue">Tanimoto: ${ad.max_tanimoto}</span>
              <span class="badge b-blue">Maha-91d: ${ad.mahalanobis_91d} (P95=${ad.p95_threshold})</span>
            </div>
            <div style="font-size:12.5px;color:#475569;word-break:break-all;">
              <b>Canonical SMILES:</b> <code>${d.canonical_smiles}</code><br>
              <b>InChIKey:</b> <code>${d.inchikey}</code>
            </div>
            <div style="margin-top:10px;font-size:12.5px;color:#334155;">
              <b>MW:</b> ${d.physchem.MolWt} &nbsp;|&nbsp;
              <b>LogP:</b> ${d.physchem.MolLogP} &nbsp;|&nbsp;
              <b>TPSA:</b> ${d.physchem.TPSA} &nbsp;|&nbsp;
              <b>HBD/HBA:</b> ${d.physchem.HBD}/${d.physchem.HBA} &nbsp;|&nbsp;
              <b>Mean Epistemic SD:</b> ${ad.mean_epistemic_sd}
            </div>
          </div>
          <div class="svg-box">${d.svg}</div>
        </div>

        <div class="row2" style="margin-top:18px;">
          <div>
            <h4 style="margin:0 0 8px;">Layer 2A &middot; Hepatic PK / CYP450</h4>${renderBars(d.compartments.layer_2A_pk_cyp)}
            <h4 style="margin:14px 0 8px;">Layer 2B &middot; BBB &amp; P-gp Transport</h4>${renderBars(d.compartments.layer_2B_bbb_pgp)}
          </div>
          <div>
            <h4 style="margin:0 0 8px;">Layer 2C &middot; Top Neuro-MIE Targets</h4>${renderBars(d.compartments.layer_2C_neuro_mie_top8)}
            <h4 style="margin:14px 0 8px;">Layer 2C &middot; Top Cellular Key Events</h4>${renderBars(d.compartments.layer_2C_cell_ke_top8)}
          </div>
        </div>
        <div class="note">${d.disclaimer}</div>
      </div>`;
  } catch (e) {
    out.innerHTML = `<div class="err">Request failed: ${e}</div>`;
  }
}

async function runMixture() {
  const out = document.getElementById('out-mixture');
  out.innerHTML = '<div class="card">Running 5-seed Layer 3 mixture prediction &amp; 6-compartment counterfactuals...</div>';
  try {
    const res = await fetch('api/predict_mixture', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        smiles_a: document.getElementById('smi-a').value,
        smiles_b: document.getElementById('smi-b').value
      })
    });
    const d = await res.json();
    if (!d.ok) { out.innerHTML = `<div class="err">${d.error}</div>`; return; }
    const m = d.mixture_prediction;
    const rCls = m.predicted_regime === 'Synergistic' ? 'b-red' : (m.predicted_regime === 'Antagonistic' ? 'b-blue' : 'b-green');
    const cfBars = (d.counterfactual_reliance || d.counterfactual_attribution || []).map(c => `
      <div class="bar-row">
        <div>${c.compartment.replaceAll('_', ' ')}</div>
        <div class="bar-bg"><div class="bar-fill" style="width:${c.share_pct}%;background:#3b5274"></div></div>
        <div style="text-align:right;font-family:monospace;"><b>${c.share_pct}%</b></div>
      </div>`).join('');

    out.innerHTML = `
      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Mixture Prediction Results:</h2>
        <table class="res-table">
          <thead>
            <tr>
              <th>Predicted Regime</th>
              <th>P(Synergy)</th>
              <th>P(Additivity)</th>
              <th>P(Antagonism)</th>
              <th>Signed &Delta;<sub>Bliss</sub> (&plusmn; SD)</th>
              <th>Cal. PK/CYP Gate</th>
              <th>Cal. BBB/P-gp Gate</th>
              <th>Pair AD Status</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><span class="badge ${rCls}">${m.predicted_regime}</span></td>
              <td style="font-family:monospace;font-weight:700;color:#b91c1c;">${(m.p_synergy*100).toFixed(1)}%</td>
              <td style="font-family:monospace;font-weight:700;color:#475569;">${(m.p_additivity*100).toFixed(1)}%</td>
              <td style="font-family:monospace;font-weight:700;color:#1e40af;">${(m.p_antagonism*100).toFixed(1)}%</td>
              <td style="font-family:monospace;font-weight:700;">${m.signed_delta_bliss >= 0 ? '+' : ''}${m.signed_delta_bliss} &plusmn; ${m.delta_epistemic_sd}</td>
              <td style="font-family:monospace;font-weight:700;">${m.cal_pk_cyp_gate}</td>
              <td style="font-family:monospace;font-weight:700;">${m.cal_bbb_pgp_gate}</td>
              <td>${adBadge(m.pair_ad_status)}</td>
            </tr>
          </tbody>
        </table>

        <div class="row2" style="margin-top:12px;">
          <div>
            <div style="font-weight:700;margin-bottom:6px;">Chemical A ${adBadge(d.chem_a.ad_tier)}</div>
            <div class="svg-box">${d.chem_a.svg}</div>
          </div>
          <div>
            <div style="font-weight:700;margin-bottom:6px;">Chemical B ${adBadge(d.chem_b.ad_tier)}</div>
            <div class="svg-box">${d.chem_b.svg}</div>
          </div>
        </div>

        <div class="tri-bar">
          <div style="width:${(m.p_antagonism*100).toFixed(1)}%;background:#1e40af;">Antag ${(m.p_antagonism*100).toFixed(1)}%</div>
          <div style="width:${(m.p_additivity*100).toFixed(1)}%;background:#64748b;">Add ${(m.p_additivity*100).toFixed(1)}%</div>
          <div style="width:${(m.p_synergy*100).toFixed(1)}%;background:#b91c1c;">Syn ${(m.p_synergy*100).toFixed(1)}%</div>
        </div>

        <h4 style="margin:16px 0 8px;">Layer 4 &middot; Baseline-Neutralized 6-Compartment Counterfactual Reliance</h4>
        ${cfBars}
        <div class="note"><b>Exposure-Context &amp; Non-Causal Disclaimer:</b> ${d.disclaimer}</div>
      </div>`;
  } catch (e) {
    out.innerHTML = `<div class="err">Request failed: ${e}</div>`;
  }
}

async function runBatch() {
  const out = document.getElementById('out-batch');
  out.innerHTML = '<div class="card">Screening batch SMILES...</div>';
  const lines = document.getElementById('smi-batch').value.split('\n').map(x => x.trim()).filter(Boolean);
  try {
    const res = await fetch('api/predict_batch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({lines})
    });
    const d = await res.json();
    if (!d.ok) { out.innerHTML = `<div class="err">${d.error}</div>`; return; }
    LAST_BATCH_ROWS = d.rows || [];
    document.getElementById('btn-dl-csv').style.display = LAST_BATCH_ROWS.length ? 'inline-block' : 'none';
    const trs = LAST_BATCH_ROWS.map(r => `<tr>
      <td>${r.Name}</td><td>${r.AD_Tier}</td><td>${r.Max_Tanimoto}</td><td>${r.BBB_Perm}</td>
      <td>${r.Max_CYP_Inh}</td><td>${r.ZF_ActivityScore}</td><td>${r.Cortical_MEA}</td><td>${r.Status}</td></tr>`).join('');
    out.innerHTML = `<div class="card"><h2 class="card-title" style="margin-bottom:8px;">Batch Prediction Results (${LAST_BATCH_ROWS.length} Chemicals):</h2>
      <table class="batch-table"><thead><tr>
        <th>Name</th><th>AD Tier</th><th>Max Tan</th><th>BBB Perm</th><th>Max CYP Inh</th><th>ZF DNT</th><th>Cortical MEA</th><th>Status</th>
      </tr></thead><tbody>${trs}</tbody></table></div>`;
  } catch (e) {
    out.innerHTML = `<div class="err">Batch screening failed: ${e}</div>`;
  }
}

function downloadBatchCSV() {
  if (!LAST_BATCH_ROWS.length) return;
  const cols = Object.keys(LAST_BATCH_ROWS[0]);
  const csv = [cols.join(','), ...LAST_BATCH_ROWS.map(r => cols.map(c => `"${String(r[c] ?? '').replaceAll('"','""')}"`).join(','))].join('\n');
  const blob = new Blob([csv], {type: 'text/csv;charset=utf-8;'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'NeuroMix_DL_Batch_Predictions.csv';
  a.click();
}
</script>
</body>
</html>
"""


def build_html_page() -> str:
    links = []
    if ICP_NUMBER:
        icp_esc = html.escape(ICP_NUMBER)
        links.append(
            f'<a class="icp-link" href="https://beian.miit.gov.cn/" target="_blank" rel="noopener noreferrer">{icp_esc}</a>'
        )
    if PSB_NUMBER:
        psb_esc = html.escape(PSB_NUMBER)
        psb_url = (
            f"https://beian.mps.gov.cn/#/query/webSearch?code={html.escape(PSB_CODE)}"
            if PSB_CODE
            else "https://beian.mps.gov.cn/"
        )
        links.append(
            f'<a class="icp-link" href="{psb_url}" target="_blank" rel="noopener noreferrer">{psb_esc}</a>'
        )
    icp_block = f'<div class="icp-row">{"".join(links)}</div>' if links else ""
    return HTML_TEMPLATE.replace("__ICP_BLOCK__", icp_block)


class NeuroMixHandler(BaseHTTPRequestHandler):
    def _send_common_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "frame-ancestors *")

    def _send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._send_common_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            data = build_html_page().encode("utf-8")
            self.send_response(200)
            self._send_common_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path.endswith("/api/template.csv"):
            data = BATCH_TEMPLATE_CSV.encode("utf-8")
            self.send_response(200)
            self._send_common_headers()
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="NeuroMix_DL_Batch_Template.csv"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/health":
            self._send_json({"status": "ok", "model": "NeuroMix-DL"})
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json({"ok": False, "error": "Invalid or oversized request payload (max 5 MB)."}, code=413)
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            path = self.path.split("?", 1)[0]
            if path.endswith("/api/predict_single"):
                self._send_json(PREDICTOR.predict_single(payload.get("smiles", "")))
            elif path.endswith("/api/predict_mixture"):
                self._send_json(PREDICTOR.predict_mixture(payload.get("smiles_a", ""), payload.get("smiles_b", "")))
            elif path.endswith("/api/predict_batch"):
                lines = payload.get("lines", [])
                if len(lines) > MAX_BATCH_ITEMS:
                    self._send_json({"ok": False, "error": f"Batch size exceeds web limit ({MAX_BATCH_ITEMS} chemicals per run)."}, code=400)
                    return
                rows = []
                for idx, line in enumerate(lines, 1):
                    if "," in line:
                        name, smi = line.split(",", 1)
                    else:
                        name, smi = f"Mol_{idx}", line
                    res = PREDICTOR.predict_single(smi.strip())
                    if res["ok"]:
                        cyp_max = max(x["prob"] for x in res["compartments"]["layer_2A_pk_cyp"] if x["task"].endswith("_Inh"))
                        bbb_p = next(x["prob"] for x in res["compartments"]["layer_2B_bbb_pgp"] if x["task"] == "BBB:Permeability")
                        rows.append({
                            "Name": name.strip(),
                            "Canonical_SMILES": res["canonical_smiles"],
                            "AD_Tier": res["applicability_domain"]["tier"],
                            "Max_Tanimoto": res["applicability_domain"]["max_tanimoto"],
                            "Maha_91d": res["applicability_domain"]["mahalanobis_91d"],
                            "BBB_Perm": round(bbb_p, 4),
                            "Max_CYP_Inh": round(cyp_max, 4),
                            "ZF_ActivityScore": res["dnt_risks"]["AO:ZF_Tanguay_ActivityScore"]["probability"],
                            "Cortical_MEA": res["dnt_risks"]["KE:MEA_Network_AnyHit"]["probability"],
                            "Cortical_Neurite": res["dnt_risks"]["KE:Cortical_Neurite_Synapse_Loss"]["probability"],
                            "Status": "OK",
                        })
                    else:
                        rows.append({
                            "Name": name.strip(), "Canonical_SMILES": smi.strip(),
                            "AD_Tier": "Excluded", "Max_Tanimoto": "", "Maha_91d": "",
                            "BBB_Perm": "", "Max_CYP_Inh": "", "ZF_ActivityScore": "",
                            "Cortical_MEA": "", "Cortical_Neurite": "", "Status": res["error"],
                        })
                self._send_json({"ok": True, "rows": rows})
            else:
                self.send_error(404)
        except Exception as e:
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(e)}, code=500)

    def log_message(self, format, *args):
        return


def main():
    global PREDICTOR, ICP_NUMBER, PSB_NUMBER, PSB_CODE
    ap = argparse.ArgumentParser(description="Launch NeuroMix-DL SMILES Predictor Web Server")
    ap.add_argument("--host", default="127.0.0.1", help="Host address (use 0.0.0.0 for cloud server)")
    ap.add_argument("--port", type=int, default=7860, help="Port number")
    ap.add_argument("--weights", default=None, help="Optional custom weights directory")
    ap.add_argument("--icp", default=None, help="Optional ICP filing identifier displayed in the footer (or set ICP_NUMBER env var)")
    ap.add_argument("--psb", default=None, help="Optional public security filing label displayed in the footer (or set PSB_NUMBER env var)")
    ap.add_argument("--psb-code", default=None, help="Optional 14-digit Public Security filing code")
    args = ap.parse_args()

    if args.icp is not None:
        ICP_NUMBER = args.icp.strip()
    if args.psb is not None:
        PSB_NUMBER = args.psb.strip()
    if args.psb_code is not None:
        PSB_CODE = args.psb_code.strip()

    print("Loading NeuroMix-DL 5-seed calibrated ensemble...")
    PREDICTOR = NeuroMixPredictor(weights_dir=args.weights)
    print(f"Ready on http://{args.host}:{args.port} (Device: {PREDICTOR.device})")
    if ICP_NUMBER:
        print(f"ICP Filing Footer Enabled: {ICP_NUMBER}")
    server = ThreadingHTTPServer((args.host, args.port), NeuroMixHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NeuroMix-DL Web Server.")


if __name__ == "__main__":
    main()
