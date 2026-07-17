# -*- coding: utf-8 -*-
"""
CDR-to-Z Distillation models for drug response prediction.

Teacher:
    CDRTeacher / CDRDRPTeacher
    X_c -> (s_c, p_c), X_d -> (s_d, p_d)
    [s_c, p_c, s_d, p_d] -> MLP -> y_hat

Student:
    CDRZStudent
    X_c -> Z_c, X_d -> Z_d
    [Z_c, Z_d] -> MLP -> y_hat

The student is trained in train_cdr_to_z_distill.py with:
    MSE(y_s, y) + alpha * MSE(y_s, y_teacher)
plus response-behavior neighborhood distillation implemented in the training script.
"""

import numpy as np
import torch
import torch.nn as nn


class ViewEncoder(nn.Module):
    """Independent encoder for one omics/fingerprint view."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPHead(nn.Module):
    """Regression head for pair-level drug response prediction."""

    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.30):
        super().__init__()
        mid = max(hidden // 2, 64)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ConsensusDiscrepancyFusion(nn.Module):
    """
    Decompose three view embeddings into consensus and discrepancy spaces.

    Input:
        h1, h2, h3: [N, hidden]

    Output:
        s: consensus embedding, [N, hidden]
        p: discrepancy embedding, [N, hidden]
        alpha: view weights used for consensus pooling, [N, 3]
    """

    def __init__(self, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        score_hidden = max(hidden // 2, 32)

        self.view_score = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, score_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(score_hidden, 1),
        )

        self.discrepancy_mlp = nn.Sequential(
            nn.LayerNorm(6 * hidden),
            nn.Linear(6 * hidden, 2 * hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )

    def forward(self, h1: torch.Tensor, h2: torch.Tensor, h3: torch.Tensor):
        H = torch.stack([h1, h2, h3], dim=1)  # [N, 3, hidden]
        logits = self.view_score(H).squeeze(-1)  # [N, 3]
        alpha = torch.softmax(logits, dim=1)
        s = torch.sum(alpha.unsqueeze(-1) * H, dim=1)  # [N, hidden]

        R = H - s.unsqueeze(1)
        R_abs = torch.abs(R)
        p_in = torch.cat(
            [R.reshape(R.shape[0], -1), R_abs.reshape(R_abs.shape[0], -1)],
            dim=-1,
        )
        p = self.discrepancy_mlp(p_in)
        return s, p, alpha


class EntityZFusion(nn.Module):
    """
    Fuse three view embeddings into one compact entity embedding Z.

    This is stronger than a pure weighted sum. It keeps attention-pooled information
    and explicit multi-view concatenation before projecting into z_dim.
    """

    def __init__(self, hidden: int = 128, z_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        score_hidden = max(hidden // 2, 32)
        self.view_score = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, score_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(score_hidden, 1),
        )
        self.project = nn.Sequential(
            nn.LayerNorm(4 * hidden),
            nn.Linear(4 * hidden, max(2 * hidden, z_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(2 * hidden, z_dim), z_dim),
            nn.LayerNorm(z_dim),
        )

    def forward(self, h1: torch.Tensor, h2: torch.Tensor, h3: torch.Tensor):
        H = torch.stack([h1, h2, h3], dim=1)  # [N, 3, hidden]
        logits = self.view_score(H).squeeze(-1)
        alpha = torch.softmax(logits, dim=1)
        pooled = torch.sum(alpha.unsqueeze(-1) * H, dim=1)
        z_in = torch.cat([h1, h2, h3, pooled], dim=-1)
        z = self.project(z_in)
        return z, alpha


class CDRTeacher(nn.Module):
    """Teacher model: explicit [s_c, p_c, s_d, p_d] readout."""

    def __init__(
        self,
        ncell: int,
        ndrug: int,
        ngepfeat: int,
        ncnvfeat: int,
        nmutfeat: int,
        nmorganfeat: int,
        npubchemfeat: int,
        nespf_feat: int,
        hidden: int = 128,
        dropout: float = 0.15,
        head_dropout: float = 0.30,
    ):
        super().__init__()
        self.ncell = int(ncell)
        self.ndrug = int(ndrug)
        self.hidden = int(hidden)

        self.gep_encoder = ViewEncoder(ngepfeat, hidden=hidden, dropout=dropout)
        self.cnv_encoder = ViewEncoder(ncnvfeat, hidden=hidden, dropout=dropout)
        self.mut_encoder = ViewEncoder(nmutfeat, hidden=hidden, dropout=dropout)

        self.morgan_encoder = ViewEncoder(nmorganfeat, hidden=hidden, dropout=dropout)
        self.pubchem_encoder = ViewEncoder(npubchemfeat, hidden=hidden, dropout=dropout)
        self.espf_encoder = ViewEncoder(nespf_feat, hidden=hidden, dropout=dropout)

        self.cell_cd = ConsensusDiscrepancyFusion(hidden=hidden, dropout=dropout)
        self.drug_cd = ConsensusDiscrepancyFusion(hidden=hidden, dropout=dropout)

        pair_dim = 4 * hidden
        self.head = MLPHead(pair_dim, hidden=max(2 * hidden, pair_dim), dropout=head_dropout)

        print(
            "[Teacher] CDRTeacher. "
            "Explicit dual-space readout [s_c,p_c,s_d,p_d]. "
            f"hidden={hidden}; Loss=MSE."
        )

    def encode_views(
        self,
        cell_gep: torch.Tensor,
        cell_cnv: torch.Tensor,
        cell_mut: torch.Tensor,
        drug_morgan: torch.Tensor,
        drug_pubchem: torch.Tensor,
        drug_espf: torch.Tensor,
    ):
        hc_gep = self.gep_encoder(cell_gep)
        hc_cnv = self.cnv_encoder(cell_cnv)
        hc_mut = self.mut_encoder(cell_mut)
        hd_morgan = self.morgan_encoder(drug_morgan)
        hd_pubchem = self.pubchem_encoder(drug_pubchem)
        hd_espf = self.espf_encoder(drug_espf)
        return hc_gep, hc_cnv, hc_mut, hd_morgan, hd_pubchem, hd_espf

    def encode_entities(
        self,
        cell_gep: torch.Tensor,
        cell_cnv: torch.Tensor,
        cell_mut: torch.Tensor,
        drug_morgan: torch.Tensor,
        drug_pubchem: torch.Tensor,
        drug_espf: torch.Tensor,
    ):
        hc_gep, hc_cnv, hc_mut, hd_morgan, hd_pubchem, hd_espf = self.encode_views(
            cell_gep, cell_cnv, cell_mut, drug_morgan, drug_pubchem, drug_espf
        )
        sc, pc, alpha_c = self.cell_cd(hc_gep, hc_cnv, hc_mut)
        sd, pd, alpha_d = self.drug_cd(hd_morgan, hd_pubchem, hd_espf)
        return {
            "sc": sc,
            "pc": pc,
            "hc_teacher": torch.cat([sc, pc], dim=-1),
            "alpha_c": alpha_c,
            "sd": sd,
            "pd": pd,
            "hd_teacher": torch.cat([sd, pd], dim=-1),
            "alpha_d": alpha_d,
        }

    def forward(
        self,
        cell_gep: torch.Tensor,
        cell_cnv: torch.Tensor,
        cell_mut: torch.Tensor,
        drug_morgan: torch.Tensor,
        drug_pubchem: torch.Tensor,
        drug_espf: torch.Tensor,
        idx_cell_drug,
        return_aux: bool = False,
        return_entities: bool = False,
    ):
        if isinstance(idx_cell_drug, np.ndarray):
            idx = torch.from_numpy(idx_cell_drug).long().to(cell_gep.device)
        else:
            idx = torch.as_tensor(idx_cell_drug, dtype=torch.long, device=cell_gep.device)

        c_idx = idx[:, 0]
        d_idx = idx[:, 1]

        E = self.encode_entities(
            cell_gep, cell_cnv, cell_mut, drug_morgan, drug_pubchem, drug_espf
        )
        pair = torch.cat([E["sc"][c_idx], E["pc"][c_idx], E["sd"][d_idx], E["pd"][d_idx]], dim=-1)
        pred = self.head(pair)

        if not return_aux and not return_entities:
            return pred

        aux = {
            "cell_alpha_mean": E["alpha_c"][c_idx].detach().mean(dim=0),
            "drug_alpha_mean": E["alpha_d"][d_idx].detach().mean(dim=0),
        }
        if return_entities:
            return pred, aux, E
        return pred, aux


class CDRZStudent(nn.Module):
    """Student model: compact entity embeddings Z_c, Z_d and pair readout [Z_c, Z_d]."""

    def __init__(
        self,
        ncell: int,
        ndrug: int,
        ngepfeat: int,
        ncnvfeat: int,
        nmutfeat: int,
        nmorganfeat: int,
        npubchemfeat: int,
        nespf_feat: int,
        hidden: int = 128,
        z_dim: int = 256,
        dropout: float = 0.15,
        head_dropout: float = 0.30,
    ):
        super().__init__()
        self.ncell = int(ncell)
        self.ndrug = int(ndrug)
        self.hidden = int(hidden)
        self.z_dim = int(z_dim)

        self.gep_encoder = ViewEncoder(ngepfeat, hidden=hidden, dropout=dropout)
        self.cnv_encoder = ViewEncoder(ncnvfeat, hidden=hidden, dropout=dropout)
        self.mut_encoder = ViewEncoder(nmutfeat, hidden=hidden, dropout=dropout)

        self.morgan_encoder = ViewEncoder(nmorganfeat, hidden=hidden, dropout=dropout)
        self.pubchem_encoder = ViewEncoder(npubchemfeat, hidden=hidden, dropout=dropout)
        self.espf_encoder = ViewEncoder(nespf_feat, hidden=hidden, dropout=dropout)

        self.cell_z = EntityZFusion(hidden=hidden, z_dim=z_dim, dropout=dropout)
        self.drug_z = EntityZFusion(hidden=hidden, z_dim=z_dim, dropout=dropout)

        pair_dim = 2 * z_dim
        self.head = MLPHead(pair_dim, hidden=max(2 * hidden, pair_dim), dropout=head_dropout)

        print(
            "[Student] CDRZStudent. "
            "Compact entity readout [Z_c,Z_d] distilled from CDR teacher. "
            f"hidden={hidden}; z_dim={z_dim}."
        )

    def encode_views(
        self,
        cell_gep: torch.Tensor,
        cell_cnv: torch.Tensor,
        cell_mut: torch.Tensor,
        drug_morgan: torch.Tensor,
        drug_pubchem: torch.Tensor,
        drug_espf: torch.Tensor,
    ):
        hc_gep = self.gep_encoder(cell_gep)
        hc_cnv = self.cnv_encoder(cell_cnv)
        hc_mut = self.mut_encoder(cell_mut)
        hd_morgan = self.morgan_encoder(drug_morgan)
        hd_pubchem = self.pubchem_encoder(drug_pubchem)
        hd_espf = self.espf_encoder(drug_espf)
        return hc_gep, hc_cnv, hc_mut, hd_morgan, hd_pubchem, hd_espf

    def encode_entities(
        self,
        cell_gep: torch.Tensor,
        cell_cnv: torch.Tensor,
        cell_mut: torch.Tensor,
        drug_morgan: torch.Tensor,
        drug_pubchem: torch.Tensor,
        drug_espf: torch.Tensor,
    ):
        hc_gep, hc_cnv, hc_mut, hd_morgan, hd_pubchem, hd_espf = self.encode_views(
            cell_gep, cell_cnv, cell_mut, drug_morgan, drug_pubchem, drug_espf
        )
        zc, alpha_c = self.cell_z(hc_gep, hc_cnv, hc_mut)
        zd, alpha_d = self.drug_z(hd_morgan, hd_pubchem, hd_espf)
        return {"zc": zc, "alpha_c": alpha_c, "zd": zd, "alpha_d": alpha_d}

    def forward(
        self,
        cell_gep: torch.Tensor,
        cell_cnv: torch.Tensor,
        cell_mut: torch.Tensor,
        drug_morgan: torch.Tensor,
        drug_pubchem: torch.Tensor,
        drug_espf: torch.Tensor,
        idx_cell_drug,
        return_aux: bool = False,
        return_entities: bool = False,
    ):
        if isinstance(idx_cell_drug, np.ndarray):
            idx = torch.from_numpy(idx_cell_drug).long().to(cell_gep.device)
        else:
            idx = torch.as_tensor(idx_cell_drug, dtype=torch.long, device=cell_gep.device)

        c_idx = idx[:, 0]
        d_idx = idx[:, 1]

        E = self.encode_entities(
            cell_gep, cell_cnv, cell_mut, drug_morgan, drug_pubchem, drug_espf
        )
        pair = torch.cat([E["zc"][c_idx], E["zd"][d_idx]], dim=-1)
        pred = self.head(pair)

        if not return_aux and not return_entities:
            return pred

        aux = {
            "cell_alpha_mean": E["alpha_c"][c_idx].detach().mean(dim=0),
            "drug_alpha_mean": E["alpha_d"][d_idx].detach().mean(dim=0),
            "cell_z_norm": E["zc"][c_idx].detach().norm(dim=-1).mean(),
            "drug_z_norm": E["zd"][d_idx].detach().norm(dim=-1).mean(),
        }
        if return_entities:
            return pred, aux, E
        return pred, aux


# Compatibility aliases.
CDRDRPTeacher = CDRTeacher
CDR_DRP_Teacher = CDRTeacher

# -----------------------------------------------------------------------------
# Stage III: fixed distilled topology + graph attention + direct/graph fusion
# -----------------------------------------------------------------------------

import torch.nn.functional as F


def build_topk_edge_index(
    embeddings: torch.Tensor,
    k: int = 10,
    add_self_loops: bool = True,
) -> torch.Tensor:
    """Build a directed exact-Top-K cosine graph.

    For every target node ``n``, the K most similar *other* nodes are used as
    incoming neighbors. Returned edges follow ``[source, target]`` convention,
    so graph attention aggregates messages from source neighbors into target.

    Parameters
    ----------
    embeddings:
        Entity matrix [N, D]. The tensor may be on CPU or GPU.
    k:
        Number of non-self neighbors retained per node.
    add_self_loops:
        Add one self-loop per node after Top-K selection.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be [N,D], got {tuple(embeddings.shape)}")
    n = int(embeddings.shape[0])
    if n < 1:
        raise ValueError("cannot build a graph with zero nodes")
    if n == 1:
        idx = torch.zeros((1,), dtype=torch.long, device=embeddings.device)
        return torch.stack([idx, idx], dim=0)

    k_eff = min(max(int(k), 1), n - 1)
    z = F.normalize(embeddings, p=2, dim=-1, eps=1e-8)
    sim = z @ z.t()
    sim = sim.clone()
    sim.fill_diagonal_(float("-inf"))

    nbr = torch.topk(sim, k=k_eff, dim=1, largest=True, sorted=False).indices
    target = torch.arange(n, device=embeddings.device).repeat_interleave(k_eff)
    source = nbr.reshape(-1)

    if add_self_loops:
        self_idx = torch.arange(n, device=embeddings.device)
        source = torch.cat([source, self_idx], dim=0)
        target = torch.cat([target, self_idx], dim=0)

    return torch.stack([source.long(), target.long()], dim=0)


def _segment_softmax(
    scores: torch.Tensor,
    index: torch.Tensor,
    num_segments: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Softmax over edges that share the same target node.

    ``scores`` is [E, H], ``index`` is [E]. PyTorch's in-place
    ``scatter_reduce_`` is used when available. A compatibility fallback is
    included for older installations.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be [E,H], got {tuple(scores.shape)}")
    e, heads = scores.shape
    expanded = index.view(e, 1).expand(e, heads)

    if hasattr(torch.Tensor, "scatter_reduce_"):
        max_per_segment = torch.full(
            (num_segments, heads),
            float("-inf"),
            dtype=scores.dtype,
            device=scores.device,
        )
        max_per_segment.scatter_reduce_(
            0, expanded, scores, reduce="amax", include_self=True
        )
        shifted = scores - max_per_segment[index]
        exp_scores = torch.exp(shifted)
        denom = torch.zeros(
            (num_segments, heads), dtype=scores.dtype, device=scores.device
        )
        denom.scatter_add_(0, expanded, exp_scores)
        return exp_scores / denom[index].clamp_min(eps)

    # Compatibility fallback. Entity graphs in this project are small
    # (hundreds of nodes), so the loop remains practical when needed.
    out = torch.empty_like(scores)
    for node in range(num_segments):
        mask = index == node
        if bool(mask.any()):
            out[mask] = torch.softmax(scores[mask], dim=0)
    return out


class SparseGraphAttentionLayer(nn.Module):
    """Sparse multi-head GAT layer operating on an edge list.

    The layer performs incoming-neighbor attention, followed by residual
    connection, GELU, dropout and LayerNorm. Output dimensionality is fixed to
    ``out_dim`` regardless of the number of heads.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.15,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError(f"out_dim={out_dim} must be divisible by heads={heads}")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.heads = int(heads)
        self.head_dim = self.out_dim // self.heads
        self.negative_slope = float(negative_slope)

        self.linear = nn.Linear(self.in_dim, self.out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(self.heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(self.heads, self.head_dim))
        self.residual = (
            nn.Identity() if self.in_dim == self.out_dim else nn.Linear(self.in_dim, self.out_dim, bias=False)
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(self.out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        if isinstance(self.residual, nn.Linear):
            nn.init.xavier_uniform_(self.residual.weight)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"x must be [N,D], got {tuple(x.shape)}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2,E]")

        n = x.shape[0]
        source, target = edge_index[0].long(), edge_index[1].long()
        h = self.linear(x).view(n, self.heads, self.head_dim)
        h_src = h[source]
        h_dst = h[target]

        e_src = (h_src * self.attn_src.unsqueeze(0)).sum(dim=-1)
        e_dst = (h_dst * self.attn_dst.unsqueeze(0)).sum(dim=-1)
        scores = F.leaky_relu(e_src + e_dst, negative_slope=self.negative_slope)
        alpha = _segment_softmax(scores, target, num_segments=n)
        alpha = self.dropout(alpha)

        messages = alpha.unsqueeze(-1) * h_src
        out = torch.zeros(
            (n, self.heads, self.head_dim),
            dtype=x.dtype,
            device=x.device,
        )
        out.index_add_(0, target, messages)
        out = out.reshape(n, self.out_dim)
        out = self.norm(self.residual(x) + self.dropout(out))
        return F.gelu(out)


class EntityGATEncoder(nn.Module):
    """Project frozen Z embeddings and refine them over a fixed entity graph."""

    def __init__(
        self,
        z_dim: int = 256,
        graph_dim: int = 128,
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.15,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        self.input_project = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, graph_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList(
            [
                SparseGraphAttentionLayer(
                    graph_dim,
                    graph_dim,
                    heads=heads,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
                for _ in range(int(layers))
            ]
        )
        self.output_norm = nn.LayerNorm(graph_dim)

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.input_project(z)
        for layer in self.layers:
            h = layer(h, edge_index)
        return self.output_norm(h)


class CDRToZGraphFusion(nn.Module):
    """Stage-III dual-path predictor from the CDR-to-Z paper.

    Inputs are frozen representations generated by the trained Teacher and
    Student:
      direct path: [s_c, p_c, s_d, p_d]
      graph path:  [g_c, g_d], where g is obtained by GAT propagation over
                   fixed Top-K graphs constructed from distilled Z.

    Only this module is optimized during Stage III.
    """

    def __init__(
        self,
        teacher_hidden: int = 128,
        z_dim: int = 256,
        graph_dim: int = 128,
        graph_layers: int = 1,
        gat_heads: int = 4,
        graph_dropout: float = 0.15,
        head_dropout: float = 0.30,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        self.teacher_hidden = int(teacher_hidden)
        self.z_dim = int(z_dim)
        self.graph_dim = int(graph_dim)

        self.cell_gat = EntityGATEncoder(
            z_dim=z_dim,
            graph_dim=graph_dim,
            layers=graph_layers,
            heads=gat_heads,
            dropout=graph_dropout,
            negative_slope=negative_slope,
        )
        self.drug_gat = EntityGATEncoder(
            z_dim=z_dim,
            graph_dim=graph_dim,
            layers=graph_layers,
            heads=gat_heads,
            dropout=graph_dropout,
            negative_slope=negative_slope,
        )

        direct_dim = 4 * teacher_hidden
        graph_pair_dim = 2 * graph_dim
        fusion_dim = direct_dim + graph_pair_dim
        self.fusion_head = MLPHead(
            fusion_dim,
            hidden=max(512, fusion_dim),
            dropout=head_dropout,
        )

    def encode_graph_entities(
        self,
        zc: torch.Tensor,
        zd: torch.Tensor,
        cell_edge_index: torch.Tensor,
        drug_edge_index: torch.Tensor,
    ):
        gc = self.cell_gat(zc, cell_edge_index)
        gd = self.drug_gat(zd, drug_edge_index)
        return gc, gd

    def predict_pairs(
        self,
        pair_index: torch.Tensor,
        teacher_entities,
        graph_entities,
    ) -> torch.Tensor:
        c_idx = pair_index[:, 0].long()
        d_idx = pair_index[:, 1].long()
        gc, gd = graph_entities

        direct = torch.cat(
            [
                teacher_entities["sc"][c_idx],
                teacher_entities["pc"][c_idx],
                teacher_entities["sd"][d_idx],
                teacher_entities["pd"][d_idx],
            ],
            dim=-1,
        )
        graph_pair = torch.cat([gc[c_idx], gd[d_idx]], dim=-1)
        return self.fusion_head(torch.cat([direct, graph_pair], dim=-1))

    def forward(
        self,
        pair_index: torch.Tensor,
        teacher_entities,
        zc: torch.Tensor,
        zd: torch.Tensor,
        cell_edge_index: torch.Tensor,
        drug_edge_index: torch.Tensor,
    ) -> torch.Tensor:
        graph_entities = self.encode_graph_entities(
            zc, zd, cell_edge_index, drug_edge_index
        )
        return self.predict_pairs(pair_index, teacher_entities, graph_entities)

# -----------------------------------------------------------------------------
# Stage III alternative: frozen Student baseline + gated graph residual
# -----------------------------------------------------------------------------

import copy


class EntityGATDeltaEncoder(nn.Module):
    """Extract graph-induced increments in a shared projected space.

    The frozen Student embedding Z is first projected into ``graph_dim``.
    A GAT then propagates information on the fixed entity graph. The returned
    delta is the propagated representation minus the unpropagated projection.
    """

    def __init__(
        self,
        z_dim: int = 256,
        graph_dim: int = 128,
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.15,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")

        self.input_project = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, graph_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList(
            [
                SparseGraphAttentionLayer(
                    graph_dim,
                    graph_dim,
                    heads=heads,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
                for _ in range(int(layers))
            ]
        )
        self.output_norm = nn.LayerNorm(graph_dim)

    def forward(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
    ):
        base = self.input_project(z)
        h = base
        for layer in self.layers:
            h = layer(h, edge_index)

        base_ref = self.output_norm(base)
        graph_ref = self.output_norm(h)
        delta = graph_ref - base_ref
        return base_ref, graph_ref, delta


class CDRToZGraphResidual(nn.Module):
    """Full model built strictly on top of the frozen Distilled-Z predictor.

    Prediction:
        y_full = y_student + delta_y_graph

    The copied Student head is frozen and always kept in evaluation mode.
    Cell and drug graph increments are independently gated before entering the
    residual head. The final residual layer is initialized to zero, therefore
    epoch 0 is exactly the Distilled-Z predictor.
    """

    def __init__(
        self,
        student_head: nn.Module,
        z_dim: int = 256,
        graph_dim: int = 128,
        graph_layers: int = 1,
        gat_heads: int = 4,
        graph_dropout: float = 0.15,
        head_dropout: float = 0.30,
        negative_slope: float = 0.2,
        gate_bias: float = -2.0,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.graph_dim = int(graph_dim)
        self.gate_bias = float(gate_bias)

        # A self-contained frozen copy ensures the Full prediction uses exactly
        # the trained Distilled-Z readout.
        self.student_head = copy.deepcopy(student_head)
        for param in self.student_head.parameters():
            param.requires_grad_(False)
        self.student_head.eval()

        self.cell_graph = EntityGATDeltaEncoder(
            z_dim=z_dim,
            graph_dim=graph_dim,
            layers=graph_layers,
            heads=gat_heads,
            dropout=graph_dropout,
            negative_slope=negative_slope,
        )
        self.drug_graph = EntityGATDeltaEncoder(
            z_dim=z_dim,
            graph_dim=graph_dim,
            layers=graph_layers,
            heads=gat_heads,
            dropout=graph_dropout,
            negative_slope=negative_slope,
        )

        gate_in_dim = z_dim + graph_dim
        gate_hidden = max(graph_dim, 64)

        self.cell_gate = nn.Sequential(
            nn.LayerNorm(gate_in_dim),
            nn.Linear(gate_in_dim, gate_hidden),
            nn.GELU(),
            nn.Dropout(graph_dropout),
            nn.Linear(gate_hidden, 1),
        )
        self.drug_gate = nn.Sequential(
            nn.LayerNorm(gate_in_dim),
            nn.Linear(gate_in_dim, gate_hidden),
            nn.GELU(),
            nn.Dropout(graph_dropout),
            nn.Linear(gate_hidden, 1),
        )

        residual_in_dim = 2 * z_dim + 2 * graph_dim
        self.residual_head = MLPHead(
            residual_in_dim,
            hidden=max(512, residual_in_dim),
            dropout=head_dropout,
        )

        self._reset_residual_parameters()

        print(
            "[Full] CDRToZGraphResidual. "
            "Frozen Distilled-Z baseline + gated cell/drug graph correction. "
            f"z_dim={z_dim}; graph_dim={graph_dim}; gate_bias={gate_bias}."
        )

    def _reset_residual_parameters(self) -> None:
        # Initially use only a small graph gate.
        for gate in (self.cell_gate, self.drug_gate):
            last = gate[-1]
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, self.gate_bias)

        # Exact identity at epoch 0: y_full == y_student.
        last = self.residual_head.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen Student baseline must never activate dropout.
        self.student_head.eval()
        return self

    def encode_graph_entities(
        self,
        zc: torch.Tensor,
        zd: torch.Tensor,
        cell_edge_index: torch.Tensor,
        drug_edge_index: torch.Tensor,
    ):
        cell_base, cell_graph, cell_delta = self.cell_graph(
            zc, cell_edge_index
        )
        drug_base, drug_graph, drug_delta = self.drug_graph(
            zd, drug_edge_index
        )

        cell_gate = torch.sigmoid(
            self.cell_gate(torch.cat([zc, cell_delta], dim=-1))
        )
        drug_gate = torch.sigmoid(
            self.drug_gate(torch.cat([zd, drug_delta], dim=-1))
        )

        return {
            "cell_base": cell_base,
            "cell_graph": cell_graph,
            "cell_delta": cell_delta,
            "cell_gate": cell_gate,
            "cell_gated_delta": cell_gate * cell_delta,
            "drug_base": drug_base,
            "drug_graph": drug_graph,
            "drug_delta": drug_delta,
            "drug_gate": drug_gate,
            "drug_gated_delta": drug_gate * drug_delta,
        }

    def predict_pairs(
        self,
        pair_index: torch.Tensor,
        zc: torch.Tensor,
        zd: torch.Tensor,
        graph_entities,
        return_aux: bool = False,
    ):
        c_idx = pair_index[:, 0].long()
        d_idx = pair_index[:, 1].long()

        z_pair = torch.cat([zc[c_idx], zd[d_idx]], dim=-1)
        base_pred = self.student_head(z_pair)

        residual_input = torch.cat(
            [
                zc[c_idx],
                zd[d_idx],
                graph_entities["cell_gated_delta"][c_idx],
                graph_entities["drug_gated_delta"][d_idx],
            ],
            dim=-1,
        )
        residual = self.residual_head(residual_input)
        pred = base_pred + residual

        if not return_aux:
            return pred

        aux = {
            "base_pred": base_pred,
            "residual": residual,
            "cell_gate": graph_entities["cell_gate"][c_idx],
            "drug_gate": graph_entities["drug_gate"][d_idx],
        }
        return pred, aux

    def forward(
        self,
        pair_index: torch.Tensor,
        zc: torch.Tensor,
        zd: torch.Tensor,
        cell_edge_index: torch.Tensor,
        drug_edge_index: torch.Tensor,
        return_aux: bool = False,
    ):
        graph_entities = self.encode_graph_entities(
            zc, zd, cell_edge_index, drug_edge_index
        )
        return self.predict_pairs(
            pair_index,
            zc,
            zd,
            graph_entities,
            return_aux=return_aux,
        )

