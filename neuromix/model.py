"""Core PyTorch neural network architectures for NeuroMix-DL."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.net(x))


class AttentivePool(nn.Module):
    """Node-level attention pooling combined with global mean and max pooling."""
    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, dim // 2), nn.SiLU(), nn.Linear(dim // 2, 1))

    def forward(self, h, batch):
        scores = self.gate(h)
        max_per_g = global_max_pool(scores, batch)[batch]
        exp_s = torch.exp(scores - max_per_g)
        denom = global_add_pool(exp_s, batch)[batch].clamp(min=1e-8)
        att = exp_s / denom
        h_att = global_add_pool(h * att, batch)
        h_mean = global_mean_pool(h, batch)
        h_max = global_max_pool(h, batch)
        return torch.cat([h_att, h_mean, h_max], dim=-1)


class NeuroMixGatedEncoder(nn.Module):
    """Four-modality gated cross-modal fusion encoder with compartment-separated prediction heads."""
    def __init__(self, tab_dim: int, node_dim: int, edge_dim: int,
                 cb_dim: int, mf_dim: int,
                 n_2a: int, n_2b: int, n_2cn: int, n_2cc: int,
                 gnn_h: int = 192, n_gnn_layers: int = 5, mod_dim: int = 384, dropout: float = 0.25):
        super().__init__()
        self.use_cb = cb_dim > 0
        self.use_mf = mf_dim > 0
        self.n_mods = 2 + int(self.use_cb) + int(self.use_mf)
        self.mod_dim = mod_dim

        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(0.30),
            ResBlock(512, 0.25),
            nn.Linear(512, mod_dim), nn.LayerNorm(mod_dim), nn.SiLU(),
        )

        self.atom_emb = nn.Linear(node_dim, gnn_h)
        self.edge_emb = nn.Linear(edge_dim, gnn_h)
        self.vn_emb = nn.Parameter(torch.zeros(1, gnn_h))
        self.convs = nn.ModuleList([
            GINEConv(
                nn.Sequential(
                    nn.Linear(gnn_h, gnn_h * 2), nn.BatchNorm1d(gnn_h * 2), nn.SiLU(),
                    nn.Dropout(0.15), nn.Linear(gnn_h * 2, gnn_h),
                ),
                edge_dim=gnn_h,
            )
            for _ in range(n_gnn_layers)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(gnn_h) for _ in range(n_gnn_layers)])
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(gnn_h, gnn_h), nn.LayerNorm(gnn_h), nn.SiLU(),
                nn.Dropout(0.15), nn.Linear(gnn_h, gnn_h),
            )
            for _ in range(n_gnn_layers - 1)
        ])
        self.jk_proj = nn.Linear(gnn_h * n_gnn_layers, gnn_h)
        self.att_pool = AttentivePool(gnn_h)
        self.gnn_proj = nn.Sequential(
            nn.Linear(gnn_h * 3, mod_dim), nn.LayerNorm(mod_dim), nn.SiLU(), nn.Dropout(dropout),
            ResBlock(mod_dim, dropout),
        )

        if self.use_cb:
            self.cb_proj = nn.Sequential(
                nn.Linear(cb_dim, mod_dim), nn.LayerNorm(mod_dim), nn.SiLU(), nn.Dropout(dropout),
                ResBlock(mod_dim, dropout),
            )
        if self.use_mf:
            self.mf_proj = nn.Sequential(
                nn.Linear(mf_dim, mod_dim), nn.LayerNorm(mod_dim), nn.SiLU(), nn.Dropout(dropout),
                ResBlock(mod_dim, dropout),
            )

        self.mod_gate = nn.Sequential(
            nn.Linear(mod_dim * self.n_mods, 128), nn.SiLU(), nn.Linear(128, self.n_mods)
        )
        self.fusion = nn.Sequential(
            nn.Linear(mod_dim * (self.n_mods + 1), 512),
            nn.LayerNorm(512), nn.SiLU(), nn.Dropout(dropout),
            ResBlock(512, dropout),
        )

        self.head_2A = nn.Sequential(ResBlock(512, 0.2), nn.Linear(512, 128), nn.SiLU(), nn.Linear(128, n_2a))
        self.head_2B = nn.Sequential(ResBlock(512, 0.2), nn.Linear(512, 64), nn.SiLU(), nn.Linear(64, n_2b))
        self.head_2Cn = nn.Sequential(ResBlock(512, 0.25), nn.Linear(512, 192), nn.SiLU(), nn.Linear(192, n_2cn))
        self.head_2Cc = nn.Sequential(ResBlock(512, 0.2), nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, n_2cc))

    def forward(self, x_tab, pyg_batch, x_cb=None, x_mf=None):
        m_tab = self.tab_proj(x_tab)

        h = self.atom_emb(pyg_batch.x)
        e = self.edge_emb(pyg_batch.edge_attr)
        num_g = int(pyg_batch.batch.max().item()) + 1
        vn = self.vn_emb.expand(num_g, -1)
        hs = []
        for li, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            h_in = h + vn[pyg_batch.batch]
            h = F.silu(bn(conv(h_in, pyg_batch.edge_index, e))) + h
            hs.append(h)
            if li < len(self.vn_mlps):
                vn = vn + self.vn_mlps[li](global_mean_pool(h, pyg_batch.batch) + vn)
        h_jk = self.jk_proj(torch.cat(hs, dim=-1))
        m_gnn = self.gnn_proj(self.att_pool(h_jk, pyg_batch.batch))

        mods = [m_tab, m_gnn]
        if self.use_cb:
            mods.append(self.cb_proj(x_cb))
        if self.use_mf:
            mods.append(self.mf_proj(x_mf))

        cat_mods = torch.cat(mods, dim=-1)
        gate_w = F.softmax(self.mod_gate(cat_mods), dim=-1)
        stacked = torch.stack(mods, dim=1)
        m_weighted = (stacked * gate_w.unsqueeze(-1)).sum(dim=1)
        z = self.fusion(torch.cat([cat_mods, m_weighted], dim=-1))

        logits = torch.cat([self.head_2A(z), self.head_2B(z), self.head_2Cn(z), self.head_2Cc(z)], dim=-1)
        return logits, z


class BilinearCrossAttentionMixtureNet(nn.Module):
    """Symmetric multi-head cross-attention and Gaussian-coupled three-state mixture interaction network."""
    def __init__(self, chem_dim: int, gate_ctx_dim: int, margin: float = 5.0, d_tok: int = 64, n_tok: int = 4):
        super().__init__()
        self.margin = margin
        self.n_tok = n_tok
        self.d_tok = d_tok

        self.tok_proj = nn.Sequential(
            nn.Linear(chem_dim, n_tok * d_tok),
            nn.LayerNorm(n_tok * d_tok),
            nn.SiLU(),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_tok, num_heads=4, dropout=0.20, batch_first=True)
        self.attn_ln = nn.LayerNorm(d_tok)

        self.main_net = nn.Sequential(
            nn.Linear(chem_dim, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.45),
            nn.Linear(96, 48), nn.SiLU(),
        )
        int_in_dim = chem_dim * 2 + n_tok * d_tok + gate_ctx_dim
        self.int_net = nn.Sequential(
            nn.Linear(int_in_dim, 320), nn.LayerNorm(320), nn.SiLU(), nn.Dropout(0.30),
            nn.Linear(320, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(160, 96), nn.LayerNorm(96), nn.SiLU(),
        )
        self.mu_head = nn.Linear(48 + 96, 1)
        self.log_sig_head = nn.Linear(48 + 96, 1)
        self.cls_res = nn.Linear(48 + 96, 3)

    def forward(self, c_a, c_b, gate_ctx):
        bsz = c_a.size(0)
        ta = self.tok_proj(c_a).view(bsz, self.n_tok, self.d_tok)
        tb = self.tok_proj(c_b).view(bsz, self.n_tok, self.d_tok)
        ab, _ = self.cross_attn(ta, tb, tb)
        ba, _ = self.cross_attn(tb, ta, ta)
        sym_att = self.attn_ln(0.5 * (ab + ba)).reshape(bsz, -1)

        x_main = c_a + c_b
        x_int = torch.cat([torch.abs(c_a - c_b), c_a * c_b, sym_att, gate_ctx], dim=-1)

        hm = self.main_net(x_main)
        hi = self.int_net(x_int)
        h = torch.cat([hm, hi], dim=-1)

        mu = self.mu_head(h).squeeze(-1)
        sigma = F.softplus(self.log_sig_head(h).squeeze(-1)) + 2.0
        z_lo = (-self.margin - mu) / sigma
        z_hi = (self.margin - mu) / sigma
        c_lo = 0.5 * (1.0 + torch.erf(z_lo / np.sqrt(2.0)))
        c_hi = 0.5 * (1.0 + torch.erf(z_hi / np.sqrt(2.0)))
        p_ant = torch.clamp(c_lo, 1e-5, 1.0 - 1e-5)
        p_add = torch.clamp(c_hi - c_lo, 1e-5, 1.0 - 1e-5)
        p_syn = torch.clamp(1.0 - c_hi, 1e-5, 1.0 - 1e-5)
        base_logits = torch.log(torch.stack([p_ant, p_add, p_syn], dim=-1))
        cls_logits = base_logits + 0.35 * torch.tanh(self.cls_res(h))
        return cls_logits, mu, sigma
