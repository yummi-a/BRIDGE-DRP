# -*- coding: utf-8 -*-
"""Train the complete three-stage CDR-to-Z framework.

Stages
------
1. Consensus-discrepancy Teacher
   [s_c, p_c, s_d, p_d] -> response

2. Unified Student distillation
   [Z_c, Z_d] -> response
   L = L_label + lambda_KD * L_KD + lambda_RBND * L_RBND
   RBND transfers response-behavior neighborhoods derived from the
   Teacher's predicted response profiles, not Teacher feature geometry.

3. Fixed distilled topology and dual-path fusion
   - Construct directed Top-K cell/drug graphs from frozen Z_c and Z_d.
   - Direct path: frozen Teacher representations [s_c, p_c, s_d, p_d].
   - Graph path: GAT-refined representations [g_c, g_d] from distilled Z.
   - Fuse both paths with an MLP to predict the final response.
   - Teacher, Student, Z embeddings, and graph topology remain frozen.

The script uses one reproducible random 9:1 holdout split.
Ten percent of the 90% development set is reserved for validation and early stopping,
so the effective train/validation/test proportions are 81%/9%/10%.

Example
-------
python train_cdr_to_z_dual_path.py \
    --data_dir ./data_input \
    --out_dir ./output/cdr_to_z_full \
    --alpha_kd 1.0 \
    --top_k 10
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from model_cdr_to_z_graph_residual import (
    CDRTeacher,
    CDRToZGraphFusion,
    CDRToZGraphResidual,
    CDRZStudent,
    build_topk_edge_index,
)
from utils_direct_3view import multiomics_data


try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:
        """Small terminal progress fallback when tqdm is not installed."""

        def __init__(self, total, desc="", unit="", dynamic_ncols=True):
            self.total = max(int(total), 1)
            self.n = 0
            self.desc = str(desc)
            self._draw()

        def _draw(self):
            pct = min(100.0, 100.0 * self.n / max(self.total, 1))
            print(
                f"\r{self.desc}: {pct:6.2f}% ({self.n}/{self.total})",
                end="",
                flush=True,
            )

        def update(self, n=1):
            self.n += int(n)
            self._draw()

        def refresh(self):
            self._draw()

        def close(self):
            self._draw()
            print()


warnings.filterwarnings("ignore", category=FutureWarning)


@contextlib.contextmanager
def suppress_stdout():
    """Hide verbose preprocessing and model-constructor messages."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@dataclass
class RandomSplit:
    split_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CDR-to-Z with response-behavior neighborhood distillation")

    # Data and protocol.
    p.add_argument("--data_dir", type=str, default="./data_input")
    p.add_argument("--out_dir", type=str, default="./output/cdr_to_z_random_9_1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test_size", type=float, default=0.10,
                   help="Random holdout test fraction. Default 0.10 gives a 9:1 development/test split.")
    p.add_argument("--val_fraction", type=float, default=0.10,
                   help="Fraction of the 90%% development set reserved for validation; default gives 81/9/10 effective split.")
    p.add_argument("--pca_dim", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="",
                   help="Example: cuda:0. Empty selects CUDA when available.")

    # Shared architecture.
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--z_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--head_dropout", type=float, default=0.30)

    # Stage I: Teacher.
    p.add_argument("--teacher_epochs", type=int, default=200)
    p.add_argument("--teacher_lr", type=float, default=1e-4)
    p.add_argument("--teacher_patience", type=int, default=25)

    # Stage II: Student.
    p.add_argument("--student_epochs", type=int, default=200)
    p.add_argument("--student_lr", type=float, default=1e-4)
    p.add_argument("--student_patience", type=int, default=25)
    p.add_argument("--alpha_kd", type=float, default=1.0,
                   help="Point-level Teacher prediction distillation weight.")
    p.add_argument("--lambda_rbnd", type=float, default=0.01,
                   help="Response-Behavior Neighborhood Distillation weight.")
    p.add_argument("--behavior_top_k", type=int, default=10,
                   help="Teacher response-behavior neighbors per entity.")
    p.add_argument("--behavior_negatives", type=int, default=10,
                   help="Hard non-neighbors added after the behavior Top-K.")
    p.add_argument("--behavior_temperature", type=float, default=0.2,
                   help="Temperature for Teacher/Student neighborhood distributions.")
    p.add_argument("--behavior_pair_batch", type=int, default=8192,
                   help="Pair batch used to precompute the full Teacher response matrix.")

    # Stage III: fixed graph and fusion.
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--graph_dim", type=int, default=128)
    p.add_argument("--graph_layers", type=int, default=1)
    p.add_argument("--gat_heads", type=int, default=4)
    p.add_argument("--graph_dropout", type=float, default=0.15)
    p.add_argument("--graph_epochs", type=int, default=200)
    p.add_argument("--graph_lr", type=float, default=1e-4)
    p.add_argument("--graph_patience", type=int, default=25)
    p.add_argument("--graph_batch", type=int, default=4096,
                   help="Pair mini-batch for Stage III. Graphs remain full-batch.")
    p.add_argument("--lambda_imp", type=float, default=0.2,
                   help="Penalty when Full has larger per-sample squared error than Student.")
    p.add_argument("--lambda_res", type=float, default=1e-4,
                   help="L2 penalty on the graph residual correction.")
    p.add_argument("--gate_bias", type=float, default=-2.0,
                   help="Initial logit for cell/drug graph reliability gates.")

    # Optimization.
    p.add_argument("--batch", type=int, default=128,
                   help="Pair batch size for Teacher and Student.")
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--save_predictions", action="store_true")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False


def choose_device(requested: str) -> torch.device:
    if requested:
        device = torch.device(requested)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    return device


def compute_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"metric shape mismatch: {y_true.shape} vs {y_pred.shape}")
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        pcc = 0.0
    else:
        pcc = float(pearsonr(y_true, y_pred)[0])
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "PCC": pcc, "R2": r2}


def make_loader(
    sample_set: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    pair = torch.as_tensor(sample_set[indices, :2], dtype=torch.long)
    y = torch.as_tensor(sample_set[indices, 2], dtype=torch.float32)
    return DataLoader(
        TensorDataset(pair, y),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
    )


def build_random_split(
    n_samples: int,
    seed: int,
    val_fraction: float,
    test_size: float,
) -> RandomSplit:
    """Create one reproducible random holdout split.

    First, ``test_size`` of all response pairs is held out as the test set.
    Then ``val_fraction`` of the remaining development records is used for
    validation and early stopping. With both values at 0.10, the effective
    train/validation/test proportions are 81%/9%/10%.
    """
    if n_samples < 3:
        raise ValueError("At least three response records are required")
    if not 0.0 < float(test_size) < 1.0:
        raise ValueError("--test_size must be between 0 and 1")
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError("--val_fraction must be between 0 and 1")

    all_idx = np.arange(n_samples, dtype=np.int64)
    train_val_idx, test_idx = train_test_split(
        all_idx,
        test_size=float(test_size),
        random_state=int(seed),
        shuffle=True,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=float(val_fraction),
        random_state=int(seed),
        shuffle=True,
    )
    return RandomSplit(
        split_id=1,
        train_idx=np.asarray(train_idx, dtype=np.int64),
        val_idx=np.asarray(val_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
    )


def shapes_from_features(features: Sequence[torch.Tensor]) -> Dict[str, int]:
    cell_gep, cell_cnv, cell_mut, drug_morgan, drug_pubchem, drug_espf = features
    return {
        "ncell": int(cell_gep.shape[0]),
        "ndrug": int(drug_morgan.shape[0]),
        "ngepfeat": int(cell_gep.shape[1]),
        "ncnvfeat": int(cell_cnv.shape[1]),
        "nmutfeat": int(cell_mut.shape[1]),
        "nmorganfeat": int(drug_morgan.shape[1]),
        "npubchemfeat": int(drug_pubchem.shape[1]),
        "nespf_feat": int(drug_espf.shape[1]),
    }


def build_teacher(args: argparse.Namespace, shapes: Mapping[str, int], device: torch.device) -> CDRTeacher:
    return CDRTeacher(
        ncell=shapes["ncell"],
        ndrug=shapes["ndrug"],
        ngepfeat=shapes["ngepfeat"],
        ncnvfeat=shapes["ncnvfeat"],
        nmutfeat=shapes["nmutfeat"],
        nmorganfeat=shapes["nmorganfeat"],
        npubchemfeat=shapes["npubchemfeat"],
        nespf_feat=shapes["nespf_feat"],
        hidden=args.hidden,
        dropout=args.dropout,
        head_dropout=args.head_dropout,
    ).to(device)


def build_student(args: argparse.Namespace, shapes: Mapping[str, int], device: torch.device) -> CDRZStudent:
    return CDRZStudent(
        ncell=shapes["ncell"],
        ndrug=shapes["ndrug"],
        ngepfeat=shapes["ngepfeat"],
        ncnvfeat=shapes["ncnvfeat"],
        nmutfeat=shapes["nmutfeat"],
        nmorganfeat=shapes["nmorganfeat"],
        npubchemfeat=shapes["npubchemfeat"],
        nespf_feat=shapes["nespf_feat"],
        hidden=args.hidden,
        z_dim=args.z_dim,
        dropout=args.dropout,
        head_dropout=args.head_dropout,
    ).to(device)


def build_graph_model(
    args: argparse.Namespace,
    student: CDRZStudent,
    device: torch.device,
) -> CDRToZGraphResidual:
    return CDRToZGraphResidual(
        student_head=student.head,
        z_dim=args.z_dim,
        graph_dim=args.graph_dim,
        graph_layers=args.graph_layers,
        gat_heads=args.gat_heads,
        graph_dropout=args.graph_dropout,
        head_dropout=args.head_dropout,
        gate_bias=args.gate_bias,
    ).to(device)



def freeze_module(module: nn.Module) -> None:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)


def save_state(path: Path, model: nn.Module, epoch: int, val_rmse: float) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": int(epoch),
            "val_rmse": float(val_rmse),
        },
        path,
    )


def load_state(path: Path, model: nn.Module, device: torch.device) -> Dict:
    payload = torch.load(path, map_location=device)
    state = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
    model.load_state_dict(state)
    return payload if isinstance(payload, dict) else {}


@torch.no_grad()
def evaluate_pair_model(
    model: nn.Module,
    loader: DataLoader,
    features: Sequence[torch.Tensor],
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    preds: List[float] = []
    trues: List[float] = []
    for pair, y in loader:
        pair = pair.to(device, non_blocking=True)
        pred = model(*features, pair)
        preds.extend(pred.detach().cpu().numpy().reshape(-1).tolist())
        trues.extend(y.numpy().reshape(-1).tolist())
    metrics = compute_metrics(trues, preds)
    return metrics, np.asarray(preds), np.asarray(trues)


def train_teacher(
    args: argparse.Namespace,
    teacher: CDRTeacher,
    train_loader: DataLoader,
    val_loader: DataLoader,
    features: Sequence[torch.Tensor],
    fold_dir: Path,
    device: torch.device,
) -> Tuple[Path, List[Dict[str, float]]]:
    optimizer = Adam(teacher.parameters(), lr=args.teacher_lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    ckpt = fold_dir / "best_teacher.pt"
    history: List[Dict[str, float]] = []
    best_rmse = math.inf
    best_epoch = 0

    progress = tqdm(
        total=args.teacher_epochs,
        desc="Stage 1/3  Teacher",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in range(1, args.teacher_epochs + 1):
        teacher.train()
        losses: List[float] = []
        for pair, y in train_loader:
            pair = pair.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = teacher(*features, pair)
            loss = F.mse_loss(pred.view(-1), y.view(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(teacher.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_metrics, _, _ = evaluate_pair_model(teacher, val_loader, features, device)
        scheduler.step(val_metrics["RMSE"])
        row = {
            "epoch": epoch,
            "train_mse": float(np.mean(losses)),
            "val_rmse": val_metrics["RMSE"],
            "val_mae": val_metrics["MAE"],
            "val_pcc": val_metrics["PCC"],
            "val_r2": val_metrics["R2"],
        }
        history.append(row)

        progress.update(1)

        if row["val_rmse"] < best_rmse:
            best_rmse = row["val_rmse"]
            best_epoch = epoch
            save_state(ckpt, teacher, epoch, best_rmse)
        elif epoch - best_epoch >= args.teacher_patience:
            progress.total = progress.n
            progress.refresh()
            break

    progress.close()
    pd.DataFrame(history).to_csv(fold_dir / "history_teacher.csv", index=False)
    load_state(ckpt, teacher, device)
    return ckpt, history



def _row_standardize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Center and scale each response profile independently."""
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
    return (x - mean) / std


def _build_behavior_candidates(
    profiles: torch.Tensor,
    top_k: int,
    hard_negatives: int,
    temperature: float,
) -> Dict[str, torch.Tensor]:
    """Build local Teacher behavior distributions.

    The candidate set contains the Teacher response-profile Top-K neighbors
    followed by the next most similar entities as hard non-neighbors.
    """
    if profiles.ndim != 2:
        raise ValueError(f"profiles must be [N,D], got {tuple(profiles.shape)}")
    n = int(profiles.shape[0])
    if n < 2:
        raise ValueError("At least two entities are required for RBND.")
    if temperature <= 0:
        raise ValueError("--behavior_temperature must be > 0")

    total_candidates = min(
        max(int(top_k), 1) + max(int(hard_negatives), 0),
        n - 1,
    )
    normalized = F.normalize(profiles, p=2, dim=-1, eps=1e-8)
    similarity = normalized @ normalized.t()
    similarity.fill_diagonal_(float("-inf"))

    values, indices = torch.topk(
        similarity,
        k=total_candidates,
        dim=1,
        largest=True,
        sorted=True,
    )
    target_prob = torch.softmax(values / float(temperature), dim=-1)

    positive_count = min(max(int(top_k), 1), total_candidates)
    positive_mask = torch.zeros_like(target_prob, dtype=torch.bool)
    positive_mask[:, :positive_count] = True

    return {
        "candidate_index": indices.long(),
        "target_probability": target_prob.detach(),
        "teacher_similarity": values.detach(),
        "positive_mask": positive_mask,
        "positive_count": torch.tensor(positive_count, device=profiles.device),
    }


@torch.no_grad()
def build_teacher_response_behavior_targets(
    args: argparse.Namespace,
    teacher: CDRTeacher,
    features: Sequence[torch.Tensor],
    shapes: Mapping[str, int],
    fold_dir: Path,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Precompute Teacher predictions for every cell-drug combination.

    No validation or test labels are used. The frozen Teacher predicts the
    complete transductive response matrix from entity features. Cell behavior
    profiles are rows of this matrix; drug behavior profiles are columns.
    """
    freeze_module(teacher)
    entities = teacher.encode_entities(*features)
    cell_repr = torch.cat([entities["sc"], entities["pc"]], dim=-1)
    drug_repr = torch.cat([entities["sd"], entities["pd"]], dim=-1)

    ncell = int(shapes["ncell"])
    ndrug = int(shapes["ndrug"])
    total_pairs = ncell * ndrug
    flat_predictions = torch.empty(
        total_pairs,
        dtype=cell_repr.dtype,
        device=device,
    )

    pair_batch = max(int(args.behavior_pair_batch), 1)
    for start in range(0, total_pairs, pair_batch):
        end = min(start + pair_batch, total_pairs)
        flat = torch.arange(start, end, device=device)
        c_idx = torch.div(flat, ndrug, rounding_mode="floor")
        d_idx = flat.remainder(ndrug)
        pair_repr = torch.cat(
            [cell_repr[c_idx], drug_repr[d_idx]],
            dim=-1,
        )
        flat_predictions[start:end] = teacher.head(pair_repr)

    response_matrix = flat_predictions.view(ncell, ndrug)

    # Compare response patterns rather than raw response offsets/scales.
    cell_profiles = _row_standardize(response_matrix)
    drug_profiles = _row_standardize(response_matrix.t())

    cell_targets = _build_behavior_candidates(
        cell_profiles,
        top_k=args.behavior_top_k,
        hard_negatives=args.behavior_negatives,
        temperature=args.behavior_temperature,
    )
    drug_targets = _build_behavior_candidates(
        drug_profiles,
        top_k=args.behavior_top_k,
        hard_negatives=args.behavior_negatives,
        temperature=args.behavior_temperature,
    )

    targets = {
        "response_matrix": response_matrix.detach(),
        "cell_candidate_index": cell_targets["candidate_index"],
        "cell_target_probability": cell_targets["target_probability"],
        "cell_teacher_similarity": cell_targets["teacher_similarity"],
        "cell_positive_mask": cell_targets["positive_mask"],
        "drug_candidate_index": drug_targets["candidate_index"],
        "drug_target_probability": drug_targets["target_probability"],
        "drug_teacher_similarity": drug_targets["teacher_similarity"],
        "drug_positive_mask": drug_targets["positive_mask"],
    }

    torch.save(
        {key: value.detach().cpu() for key, value in targets.items()},
        fold_dir / "teacher_response_behavior.pt",
    )

    summary = {
        "response_matrix_shape": [ncell, ndrug],
        "cell_candidate_count": int(targets["cell_candidate_index"].shape[1]),
        "drug_candidate_count": int(targets["drug_candidate_index"].shape[1]),
        "behavior_top_k": int(args.behavior_top_k),
        "behavior_negatives": int(args.behavior_negatives),
        "behavior_temperature": float(args.behavior_temperature),
        "response_mean": float(response_matrix.mean().cpu()),
        "response_std": float(response_matrix.std(unbiased=False).cpu()),
    }
    with (fold_dir / "teacher_response_behavior_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return targets


def _behavior_neighborhood_kl(
    z: torch.Tensor,
    anchors: torch.Tensor,
    candidate_index: torch.Tensor,
    target_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """KL(P_teacher || P_student) on local response-behavior candidates."""
    anchors = torch.unique(anchors.long())
    if anchors.numel() == 0:
        return torch.zeros((), dtype=z.dtype, device=z.device)

    z_norm = F.normalize(z, p=2, dim=-1, eps=1e-8)
    candidates = candidate_index[anchors]
    anchor_z = z_norm[anchors].unsqueeze(1)
    candidate_z = z_norm[candidates]
    student_logits = (anchor_z * candidate_z).sum(dim=-1) / float(temperature)
    student_log_prob = F.log_softmax(student_logits, dim=-1)
    teacher_prob = target_probability[anchors].detach()

    return F.kl_div(
        student_log_prob,
        teacher_prob,
        reduction="batchmean",
    )


def response_behavior_neighborhood_loss(
    student_entities: Mapping[str, torch.Tensor],
    pair_index: torch.Tensor,
    behavior_targets: Mapping[str, torch.Tensor],
    temperature: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Distill cell and drug response-behavior neighborhoods into Z."""
    cell_loss = _behavior_neighborhood_kl(
        z=student_entities["zc"],
        anchors=pair_index[:, 0],
        candidate_index=behavior_targets["cell_candidate_index"],
        target_probability=behavior_targets["cell_target_probability"],
        temperature=temperature,
    )
    drug_loss = _behavior_neighborhood_kl(
        z=student_entities["zd"],
        anchors=pair_index[:, 1],
        candidate_index=behavior_targets["drug_candidate_index"],
        target_probability=behavior_targets["drug_target_probability"],
        temperature=temperature,
    )
    total = 0.5 * (cell_loss + drug_loss)
    return total, cell_loss, drug_loss



def train_student(
    args: argparse.Namespace,
    student: CDRZStudent,
    train_loader: DataLoader,
    val_loader: DataLoader,
    features: Sequence[torch.Tensor],
    behavior_targets: Mapping[str, torch.Tensor],
    fold_dir: Path,
    device: torch.device,
) -> Tuple[Path, List[Dict[str, float]]]:
    optimizer = Adam(
        student.parameters(),
        lr=args.student_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )
    ckpt = fold_dir / "best_student_rbnd.pt"
    history: List[Dict[str, float]] = []
    best_rmse = math.inf
    best_epoch = 0

    teacher_response_matrix = behavior_targets["response_matrix"]

    progress = tqdm(
        total=args.student_epochs,
        desc="Stage 2/3  Student + RBND",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in range(1, args.student_epochs + 1):
        student.train()
        total_losses: List[float] = []
        label_losses: List[float] = []
        kd_losses: List[float] = []
        rbnd_losses: List[float] = []
        cell_rbnd_losses: List[float] = []
        drug_rbnd_losses: List[float] = []

        for pair, y in train_loader:
            pair = pair.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # Point-level response distillation uses the frozen Teacher's
            # precomputed prediction for this cell-drug pair.
            pred_t = teacher_response_matrix[
                pair[:, 0].long(),
                pair[:, 1].long(),
            ]

            pred_s, _, student_entities = student(
                *features,
                pair,
                return_aux=True,
                return_entities=True,
            )

            label_loss = F.mse_loss(pred_s.view(-1), y.view(-1))
            kd_loss = F.mse_loss(
                pred_s.view(-1),
                pred_t.detach().view(-1),
            )

            if args.lambda_rbnd > 0:
                rbnd_loss, cell_rbnd, drug_rbnd = (
                    response_behavior_neighborhood_loss(
                        student_entities=student_entities,
                        pair_index=pair,
                        behavior_targets=behavior_targets,
                        temperature=args.behavior_temperature,
                    )
                )
            else:
                zero = torch.zeros((), dtype=pred_s.dtype, device=device)
                rbnd_loss = zero
                cell_rbnd = zero
                drug_rbnd = zero

            loss = (
                label_loss
                + args.alpha_kd * kd_loss
                + args.lambda_rbnd * rbnd_loss
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                student.parameters(),
                args.grad_clip,
            )
            optimizer.step()

            total_losses.append(float(loss.detach().cpu()))
            label_losses.append(float(label_loss.detach().cpu()))
            kd_losses.append(float(kd_loss.detach().cpu()))
            rbnd_losses.append(float(rbnd_loss.detach().cpu()))
            cell_rbnd_losses.append(float(cell_rbnd.detach().cpu()))
            drug_rbnd_losses.append(float(drug_rbnd.detach().cpu()))

        val_metrics, _, _ = evaluate_pair_model(
            student,
            val_loader,
            features,
            device,
        )
        scheduler.step(val_metrics["RMSE"])

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(total_losses)),
            "label_mse": float(np.mean(label_losses)),
            "prediction_kd_mse": float(np.mean(kd_losses)),
            "rbnd_loss": float(np.mean(rbnd_losses)),
            "cell_rbnd_loss": float(np.mean(cell_rbnd_losses)),
            "drug_rbnd_loss": float(np.mean(drug_rbnd_losses)),
            "val_rmse": val_metrics["RMSE"],
            "val_mae": val_metrics["MAE"],
            "val_pcc": val_metrics["PCC"],
            "val_r2": val_metrics["R2"],
        }
        history.append(row)

        progress.update(1)

        if row["val_rmse"] < best_rmse:
            best_rmse = row["val_rmse"]
            best_epoch = epoch
            save_state(ckpt, student, epoch, best_rmse)
        elif epoch - best_epoch >= args.student_patience:
            progress.total = progress.n
            progress.refresh()
            break

    progress.close()
    pd.DataFrame(history).to_csv(
        fold_dir / "history_student_rbnd.csv",
        index=False,
    )
    load_state(ckpt, student, device)
    return ckpt, history


@torch.no_grad()
def cache_frozen_entities(
    teacher: CDRTeacher,
    student: CDRZStudent,
    features: Sequence[torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    freeze_module(teacher)
    freeze_module(student)
    teacher_entities_all = teacher.encode_entities(*features)
    student_entities_all = student.encode_entities(*features)

    teacher_fixed = {
        key: teacher_entities_all[key].detach()
        for key in ("sc", "pc", "sd", "pd")
    }
    zc = student_entities_all["zc"].detach()
    zd = student_entities_all["zd"].detach()
    return teacher_fixed, zc, zd


@torch.no_grad()
def evaluate_graph_residual_model(
    model: CDRToZGraphResidual,
    loader: DataLoader,
    zc: torch.Tensor,
    zd: torch.Tensor,
    cell_edges: torch.Tensor,
    drug_edges: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, Dict[str, float]]:
    model.eval()
    graph_entities = model.encode_graph_entities(
        zc, zd, cell_edges, drug_edges
    )

    preds: List[float] = []
    trues: List[float] = []
    base_preds: List[float] = []
    residuals: List[float] = []
    cell_gates: List[float] = []
    drug_gates: List[float] = []

    for pair, y in loader:
        pair = pair.to(device, non_blocking=True)
        pred, aux = model.predict_pairs(
            pair,
            zc,
            zd,
            graph_entities,
            return_aux=True,
        )
        preds.extend(pred.detach().cpu().numpy().reshape(-1).tolist())
        trues.extend(y.numpy().reshape(-1).tolist())
        base_preds.extend(
            aux["base_pred"].detach().cpu().numpy().reshape(-1).tolist()
        )
        residuals.extend(
            aux["residual"].detach().cpu().numpy().reshape(-1).tolist()
        )
        cell_gates.extend(
            aux["cell_gate"].detach().cpu().numpy().reshape(-1).tolist()
        )
        drug_gates.extend(
            aux["drug_gate"].detach().cpu().numpy().reshape(-1).tolist()
        )

    diagnostics = {
        "base_rmse": compute_metrics(trues, base_preds)["RMSE"],
        "residual_mean": float(np.mean(residuals)),
        "residual_abs_mean": float(np.mean(np.abs(residuals))),
        "residual_std": float(np.std(residuals)),
        "cell_gate_mean": float(np.mean(cell_gates)),
        "drug_gate_mean": float(np.mean(drug_gates)),
    }
    return (
        compute_metrics(trues, preds),
        np.asarray(preds),
        np.asarray(trues),
        diagnostics,
    )


def train_graph_residual(
    args: argparse.Namespace,
    model: CDRToZGraphResidual,
    train_loader: DataLoader,
    val_loader: DataLoader,
    zc: torch.Tensor,
    zd: torch.Tensor,
    cell_edges: torch.Tensor,
    drug_edges: torch.Tensor,
    fold_dir: Path,
    device: torch.device,
) -> Tuple[Path, List[Dict[str, float]]]:
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = Adam(
        trainable_parameters,
        lr=args.graph_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )
    ckpt = fold_dir / "best_graph_residual.pt"
    history: List[Dict[str, float]] = []

    # Epoch 0 is exactly the frozen Distilled-Z predictor because the residual
    # output layer is initialized to zero.
    initial_metrics, _, _, initial_diag = evaluate_graph_residual_model(
        model,
        val_loader,
        zc,
        zd,
        cell_edges,
        drug_edges,
        device,
    )
    best_rmse = initial_metrics["RMSE"]
    best_epoch = 0
    save_state(ckpt, model, best_epoch, best_rmse)

    initial_row = {
        "epoch": 0,
        "train_loss": float("nan"),
        "train_mse": float("nan"),
        "train_improvement_penalty": float("nan"),
        "train_residual_penalty": float("nan"),
        "val_rmse": initial_metrics["RMSE"],
        "val_mae": initial_metrics["MAE"],
        "val_pcc": initial_metrics["PCC"],
        "val_r2": initial_metrics["R2"],
        **{f"val_{k}": v for k, v in initial_diag.items()},
    }
    history.append(initial_row)
    print(
        f"[Split {fold_dir.name}][GraphResidual] Ep 000 "
        f"Full=Student ValRMSE={initial_metrics['RMSE']:.4f} "
        f"CellGate={initial_diag['cell_gate_mean']:.4f} "
        f"DrugGate={initial_diag['drug_gate_mean']:.4f}",
        flush=True,
    )

    for epoch in range(1, args.graph_epochs + 1):
        model.train()
        total_losses: List[float] = []
        mse_losses: List[float] = []
        imp_losses: List[float] = []
        res_losses: List[float] = []
        cell_gate_values: List[float] = []
        drug_gate_values: List[float] = []

        for pair, y in train_loader:
            pair = pair.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            pred, aux = model(
                pair,
                zc,
                zd,
                cell_edges,
                drug_edges,
                return_aux=True,
            )
            pred = pred.view(-1)
            y = y.view(-1)
            base_pred = aux["base_pred"].detach().view(-1)
            residual = aux["residual"].view(-1)

            full_sq_error = (pred - y).pow(2)
            base_sq_error = (base_pred - y).pow(2)

            mse_loss = full_sq_error.mean()
            improvement_penalty = F.relu(
                full_sq_error - base_sq_error
            ).mean()
            residual_penalty = residual.pow(2).mean()

            loss = (
                mse_loss
                + args.lambda_imp * improvement_penalty
                + args.lambda_res * residual_penalty
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                trainable_parameters,
                args.grad_clip,
            )
            optimizer.step()

            total_losses.append(float(loss.detach().cpu()))
            mse_losses.append(float(mse_loss.detach().cpu()))
            imp_losses.append(float(improvement_penalty.detach().cpu()))
            res_losses.append(float(residual_penalty.detach().cpu()))
            cell_gate_values.append(
                float(aux["cell_gate"].detach().mean().cpu())
            )
            drug_gate_values.append(
                float(aux["drug_gate"].detach().mean().cpu())
            )

        val_metrics, _, _, val_diag = evaluate_graph_residual_model(
            model,
            val_loader,
            zc,
            zd,
            cell_edges,
            drug_edges,
            device,
        )
        scheduler.step(val_metrics["RMSE"])

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(total_losses)),
            "train_mse": float(np.mean(mse_losses)),
            "train_improvement_penalty": float(np.mean(imp_losses)),
            "train_residual_penalty": float(np.mean(res_losses)),
            "train_cell_gate_mean": float(np.mean(cell_gate_values)),
            "train_drug_gate_mean": float(np.mean(drug_gate_values)),
            "val_rmse": val_metrics["RMSE"],
            "val_mae": val_metrics["MAE"],
            "val_pcc": val_metrics["PCC"],
            "val_r2": val_metrics["R2"],
            **{f"val_{k}": v for k, v in val_diag.items()},
        }
        history.append(row)

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"[Split {fold_dir.name}][GraphResidual] Ep {epoch:03d} "
                f"Loss={row['train_loss']:.4f} "
                f"MSE={row['train_mse']:.4f} "
                f"Imp={row['train_improvement_penalty']:.4f} "
                f"ValRMSE={row['val_rmse']:.4f} "
                f"BaseRMSE={row['val_base_rmse']:.4f} "
                f"|Res|={row['val_residual_abs_mean']:.4f} "
                f"GateC={row['val_cell_gate_mean']:.4f} "
                f"GateD={row['val_drug_gate_mean']:.4f}",
                flush=True,
            )

        if row["val_rmse"] < best_rmse - 1e-8:
            best_rmse = row["val_rmse"]
            best_epoch = epoch
            save_state(ckpt, model, epoch, best_rmse)
        elif epoch - best_epoch >= args.graph_patience:
            print(
                f"[GraphResidual] early stop at {epoch}; "
                f"best epoch={best_epoch}, best ValRMSE={best_rmse:.4f}",
                flush=True,
            )
            break

    pd.DataFrame(history).to_csv(
        fold_dir / "history_graph_residual.csv",
        index=False,
    )
    payload = load_state(ckpt, model, device)
    print(
        f"[GraphResidual] selected epoch={payload.get('epoch', best_epoch)}; "
        f"ValRMSE={payload.get('val_rmse', best_rmse):.4f}. "
        "Epoch 0 means Full fell back exactly to Distilled-Z.",
        flush=True,
    )
    return ckpt, history



# -----------------------------------------------------------------------------
# Stage III: Teacher direct path + distilled-Z graph path
# -----------------------------------------------------------------------------

def build_dual_path_model(
    args: argparse.Namespace,
    device: torch.device,
) -> CDRToZGraphFusion:
    """Build the paper-aligned dual-path fusion module.

    The Teacher and Student encoders are already frozen outside this module.
    Only the GAT encoders and the final fusion head are optimized.
    """
    return CDRToZGraphFusion(
        teacher_hidden=args.hidden,
        z_dim=args.z_dim,
        graph_dim=args.graph_dim,
        graph_layers=args.graph_layers,
        gat_heads=args.gat_heads,
        graph_dropout=args.graph_dropout,
        head_dropout=args.head_dropout,
    ).to(device)


@torch.no_grad()
def evaluate_dual_path_model(
    model: CDRToZGraphFusion,
    loader: DataLoader,
    teacher_entities: Mapping[str, torch.Tensor],
    zc: torch.Tensor,
    zd: torch.Tensor,
    cell_edges: torch.Tensor,
    drug_edges: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    graph_entities = model.encode_graph_entities(
        zc, zd, cell_edges, drug_edges
    )

    preds: List[float] = []
    trues: List[float] = []
    for pair, y in loader:
        pair = pair.to(device, non_blocking=True)
        pred = model.predict_pairs(
            pair,
            teacher_entities,
            graph_entities,
        )
        preds.extend(pred.detach().cpu().numpy().reshape(-1).tolist())
        trues.extend(y.numpy().reshape(-1).tolist())

    return (
        compute_metrics(trues, preds),
        np.asarray(preds),
        np.asarray(trues),
    )


def train_dual_path_fusion(
    args: argparse.Namespace,
    model: CDRToZGraphFusion,
    train_loader: DataLoader,
    val_loader: DataLoader,
    teacher_entities: Mapping[str, torch.Tensor],
    zc: torch.Tensor,
    zd: torch.Tensor,
    cell_edges: torch.Tensor,
    drug_edges: torch.Tensor,
    fold_dir: Path,
    device: torch.device,
) -> Tuple[Path, List[Dict[str, float]]]:
    """Optimize only the Stage-III GAT encoders and dual-path fusion head."""
    optimizer = Adam(
        model.parameters(),
        lr=args.graph_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )
    ckpt = fold_dir / "best_dual_path_fusion.pt"
    history: List[Dict[str, float]] = []
    best_rmse = math.inf
    best_epoch = 0

    progress = tqdm(
        total=args.graph_epochs,
        desc="Stage 3/3  Dual-Path Fusion",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in range(1, args.graph_epochs + 1):
        model.train()
        losses: List[float] = []

        for pair, y in train_loader:
            pair = pair.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1)

            # Recompute graph embeddings because GAT parameters are trainable.
            pred = model(
                pair,
                teacher_entities,
                zc,
                zd,
                cell_edges,
                drug_edges,
            ).view(-1)
            loss = F.mse_loss(pred, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_metrics, _, _ = evaluate_dual_path_model(
            model,
            val_loader,
            teacher_entities,
            zc,
            zd,
            cell_edges,
            drug_edges,
            device,
        )
        scheduler.step(val_metrics["RMSE"])

        row = {
            "epoch": epoch,
            "train_mse": float(np.mean(losses)),
            "val_rmse": val_metrics["RMSE"],
            "val_mae": val_metrics["MAE"],
            "val_pcc": val_metrics["PCC"],
            "val_r2": val_metrics["R2"],
        }
        history.append(row)

        progress.update(1)

        if row["val_rmse"] < best_rmse - 1e-8:
            best_rmse = row["val_rmse"]
            best_epoch = epoch
            save_state(ckpt, model, epoch, best_rmse)
        elif epoch - best_epoch >= args.graph_patience:
            progress.total = progress.n
            progress.refresh()
            break

    progress.close()
    pd.DataFrame(history).to_csv(
        fold_dir / "history_dual_path_fusion.csv",
        index=False,
    )
    load_state(ckpt, model, device)
    return ckpt, history

def aggregate_reports(fold_reports: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    metric_cols = ["RMSE", "MAE", "PCC", "R2"]
    rows = []
    for variant, group in fold_reports.groupby("Variant", sort=False):
        row = {"Variant": variant}
        for col in metric_cols:
            values = group[col].astype(float).to_numpy()
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=0))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    return summary


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    device = choose_device(args.device)
    set_seed(args.seed)

    with suppress_stdout():
        loaded = multiomics_data(args.data_dir, pca_dim=args.pca_dim)
    feature_cpu = list(loaded[:6])
    drug_ids = loaded[6]
    sample_tensor = loaded[7]
    sample_set = sample_tensor.detach().cpu().numpy().astype(np.float32)
    features = tuple(x.to(device) for x in feature_cpu)
    shapes = shapes_from_features(features)

    split = build_random_split(
        n_samples=len(sample_set),
        seed=args.seed,
        val_fraction=args.val_fraction,
        test_size=args.test_size,
    )
    splits = [split]

    all_rows: List[Dict[str, float]] = []

    for split in splits:
        set_seed(args.seed)
        fold_dir = out_dir / f"random_split_seed{args.seed}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            fold_dir / "split.npz",
            train_idx=split.train_idx,
            val_idx=split.val_idx,
            test_idx=split.test_idx,
        )
        train_loader = make_loader(
            sample_set, split.train_idx, args.batch, True, args.num_workers
        )
        val_loader = make_loader(
            sample_set, split.val_idx, args.batch, False, args.num_workers
        )
        test_loader = make_loader(
            sample_set, split.test_idx, args.batch, False, args.num_workers
        )

        # Stage I.
        with suppress_stdout():
            teacher = build_teacher(args, shapes, device)
        teacher_ckpt, _ = train_teacher(
            args, teacher, train_loader, val_loader, features, fold_dir, device
        )
        teacher_test, teacher_pred, y_test = evaluate_pair_model(
            teacher, test_loader, features, device
        )
        all_rows.append({"split": "random_9_1", "seed": args.seed, "Variant": "CDR Teacher", **teacher_test})

        # Stage II: point-response KD + response-behavior neighborhood KD.
        behavior_targets = build_teacher_response_behavior_targets(
            args=args,
            teacher=teacher,
            features=features,
            shapes=shapes,
            fold_dir=fold_dir,
            device=device,
        )
        with suppress_stdout():
            student = build_student(args, shapes, device)
        student_ckpt, _ = train_student(
            args=args,
            student=student,
            train_loader=train_loader,
            val_loader=val_loader,
            features=features,
            behavior_targets=behavior_targets,
            fold_dir=fold_dir,
            device=device,
        )
        student_test, student_pred, y_test_student = evaluate_pair_model(
            student, test_loader, features, device
        )
        all_rows.append({"split": "random_9_1", "seed": args.seed, "Variant": "Distilled-Z + RBND", **student_test})

        if not np.allclose(y_test, y_test_student):
            raise RuntimeError("Teacher and Student test-label ordering differs")

        # Freeze representations and construct the exact Top-10 topology once.
        teacher_fixed, zc, zd = cache_frozen_entities(teacher, student, features)
        cell_edges = build_topk_edge_index(zc, k=args.top_k, add_self_loops=True)
        drug_edges = build_topk_edge_index(zd, k=args.top_k, add_self_loops=True)
        torch.save(
            {
                "zc": zc.detach().cpu(),
                "zd": zd.detach().cpu(),
                "cell_edge_index": cell_edges.detach().cpu(),
                "drug_edge_index": drug_edges.detach().cpu(),
            },
            fold_dir / "distilled_topology.pt",
        )

        # Stage III uses a larger pair batch but unchanged full entity graphs.
        graph_train_loader = make_loader(
            sample_set, split.train_idx, args.graph_batch, True, args.num_workers
        )
        graph_val_loader = make_loader(
            sample_set, split.val_idx, args.graph_batch, False, args.num_workers
        )
        graph_test_loader = make_loader(
            sample_set, split.test_idx, args.graph_batch, False, args.num_workers
        )

        with suppress_stdout():
            graph_model = build_dual_path_model(args, device)
        graph_ckpt, _ = train_dual_path_fusion(
            args=args,
            model=graph_model,
            train_loader=graph_train_loader,
            val_loader=graph_val_loader,
            teacher_entities=teacher_fixed,
            zc=zc,
            zd=zd,
            cell_edges=cell_edges,
            drug_edges=drug_edges,
            fold_dir=fold_dir,
            device=device,
        )
        full_test, full_pred, y_test_full = evaluate_dual_path_model(
            model=graph_model,
            loader=graph_test_loader,
            teacher_entities=teacher_fixed,
            zc=zc,
            zd=zd,
            cell_edges=cell_edges,
            drug_edges=drug_edges,
            device=device,
        )
        all_rows.append({
            "split": "random_9_1",
            "seed": args.seed,
            "Variant": "Dual-Path Fusion (Full Model)",
            **full_test,
        })

        if not np.allclose(y_test, y_test_full):
            raise RuntimeError("Graph model test-label ordering differs")

        fold_report = pd.DataFrame(all_rows)
        fold_report.to_csv(fold_dir / "metrics.csv", index=False)

        if args.save_predictions:
            pair_test = sample_set[split.test_idx, :2].astype(np.int64)
            pd.DataFrame(
                {
                    "cell_index": pair_test[:, 0],
                    "drug_index": pair_test[:, 1],
                    "y_true": y_test,
                    "pred_teacher": teacher_pred,
                    "pred_student": student_pred,
                    "pred_full": full_pred,
                }
            ).to_csv(fold_dir / "test_predictions.csv", index=False)

        # One self-contained state bundle for this fold. Raw data/PCA inputs are
        # still loaded through utils_direct_3view.py at inference time.
        torch.save(
            {
                "teacher_state": teacher.state_dict(),
                "student_state": student.state_dict(),
                "dual_path_fusion_state": graph_model.state_dict(),
                "teacher_entities": {k: v.detach().cpu() for k, v in teacher_fixed.items()},
                "zc": zc.detach().cpu(),
                "zd": zd.detach().cpu(),
                "cell_edge_index": cell_edges.detach().cpu(),
                "drug_edge_index": drug_edges.detach().cpu(),
                "teacher_response_matrix": behavior_targets[
                    "response_matrix"
                ].detach().cpu(),
                "cell_behavior_candidates": behavior_targets[
                    "cell_candidate_index"
                ].detach().cpu(),
                "cell_behavior_probabilities": behavior_targets[
                    "cell_target_probability"
                ].detach().cpu(),
                "drug_behavior_candidates": behavior_targets[
                    "drug_candidate_index"
                ].detach().cpu(),
                "drug_behavior_probabilities": behavior_targets[
                    "drug_target_probability"
                ].detach().cpu(),
                "shapes": shapes,
                "drug_ids": drug_ids,
                "split": {
                    "train_idx": split.train_idx,
                    "val_idx": split.val_idx,
                    "test_idx": split.test_idx,
                },
                "config": vars(args),
            },
            fold_dir / "cdr_to_z_dual_path_bundle.pt",
        )

        del teacher, student, graph_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(out_dir / "metrics_random_9_1.csv", index=False)

    full_row = metrics.loc[
        metrics["Variant"] == "Dual-Path Fusion (Full Model)"
    ].iloc[-1]
    print(
        f"Dual-Path Fusion (Full Model)    "
        f"RMSE={full_row['RMSE']:.4f} "
        f"MAE={full_row['MAE']:.4f} "
        f"PCC={full_row['PCC']:.4f} "
        f"R2={full_row['R2']:.4f}"
    )


if __name__ == "__main__":
    main()
