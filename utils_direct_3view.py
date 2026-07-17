# -*- coding: utf-8 -*-
"""
Clean Direct 3-View DRP data loader.

Base setting:
  Cell views: GEP + CNV + MUT
  Drug views: Morgan + PubChem + ESPF
  Each view is z-scored and PCA-reduced independently.
  No graph construction, no response-matrix feature, no label-aware routing.

Required files under --data_dir:
  - GEP.csv / gep.csv / expression.csv / EXP.csv
  - CNV.csv / cnv.csv / copy_number.csv / copy.csv
  - MUT.csv / mut.csv / mutation.csv / OmicsSomaticMutations.csv
  - drug_fingerprints.csv / fingerprint.csv
  - drug_pubchem.csv / pubchem_fingerprints.csv / PubChem.csv
  - drug_espf.csv / espf_fingerprints.csv / ESPF.csv
  - ic50.csv / IC50.csv / response.csv / drug_response.csv

Optional:
  - cell_line_order.csv / cell_order.csv
  - drug_info.csv / drug.csv / drug_smiles.csv for drug-name -> CID mapping

Return:
  cell_gep, cell_cnv, cell_mut,
  drug_morgan, drug_pubchem, drug_espf,
  drug_ids, sample_set
where sample_set columns are [cell_index, drug_index, response].
"""

import re
import time
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PCA_D = 128


def _read_csv_auto(path: Path) -> pd.DataFrame:
    path = Path(path)
    for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
        try:
            return pd.read_csv(path, header=0, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, header=0, low_memory=False)


def _find_file(data_dir: Path, candidates: Iterable[str], required: bool = True) -> Path:
    for name in candidates:
        p = data_dir / name
        if p.exists():
            return p
    if required:
        raise FileNotFoundError(f"Cannot find any of {list(candidates)} under {data_dir}")
    return None


def _norm_cell_value(x) -> str:
    if pd.isna(x):
        return ""
    x = str(x).strip().upper()
    # ACH-000001 and ACH000001 will be aligned.
    return re.sub(r"[^A-Z0-9]", "", x)


def _norm_cell_id(s: pd.Series) -> pd.Series:
    return s.apply(_norm_cell_value)


def _norm_cid(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)


def _pick_col(df: pd.DataFrame, candidates: Iterable[str], required: bool = True, name: str = "column"):
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in lower_map:
            return lower_map[key]
    if required:
        raise ValueError(f"Cannot find {name}. candidates={list(candidates)}. available={list(df.columns)[:80]}")
    return None


def _numeric_matrix(df: pd.DataFrame, drop_cols: List[str]) -> np.ndarray:
    cols = [c for c in drop_cols if c in df.columns]
    return df.drop(columns=cols).apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32)


def _pca_zscore(X: np.ndarray, d: int = PCA_D, name: str = "feature") -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    X = np.nan_to_num(X, 0.0, 0.0, 0.0)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
        print(f"[PCA] {name}: skip because shape={X.shape}")
        return X.astype(np.float32)

    X = StandardScaler().fit_transform(X)
    d = min(int(d), min(X.shape))
    if X.shape[1] > d:
        pca = PCA(n_components=d, random_state=0)
        X = pca.fit_transform(X)
        print(f"[PCA] {name}: raw_dim -> {d}, EV={pca.explained_variance_ratio_.sum():.4f}")
    else:
        print(f"[PCA] {name}: keep dim={X.shape[1]}")
    return X.astype(np.float32)


def _read_cell_view(csv_path: Path, view_name: str):
    df = _read_csv_auto(csv_path)
    cell_col = _pick_col(
        df,
        ["cell_line", "cell_name", "CellLine", "CellLineName", "CELL_LINE_NAME", "ModelID", "DepMap_ID", "Cell Name"],
        required=False,
        name=f"{view_name} cell id column",
    )
    if cell_col is None:
        cell_col = df.columns[0]
    df["_norm_id"] = _norm_cell_id(df[cell_col])
    df = df[df["_norm_id"] != ""].drop_duplicates("_norm_id", keep="first").copy()
    df = df.set_index("_norm_id", drop=False)
    print(f"[cell-view] {view_name}: raw={df.shape}, id_col={cell_col}, unique={df.index.nunique()}")
    return df, cell_col


def _extract_cell_matrix(df: pd.DataFrame, cell_col, ordered_cells: List[str], view_name: str) -> np.ndarray:
    aligned = df.loc[ordered_cells].copy()
    drop_cols = [
        cell_col, "CellName", "cell_line", "cell_name", "CellLine", "CellLineName", "CELL_LINE_NAME",
        "ModelID", "DepMap_ID", "CosmicId", "Unnamed: 0", "Sequencing", "IsDefault", "Cell Name", "_norm_id",
    ]
    X = _numeric_matrix(aligned, drop_cols)
    if X.shape[1] == 0:
        raise RuntimeError(f"{view_name} has no numeric feature columns after dropping id columns")
    print(f"[cell-view] {view_name}: aligned matrix={X.shape}")
    return X


def _read_drug_feature(csv_path: Path, view_name: str = "drug feature") -> Tuple[List[int], np.ndarray]:
    df = _read_csv_auto(csv_path)
    id_col = _pick_col(
        df,
        ["CID", "cid", "PubChem_CID", "pubchem_cid", "PubChemCID", "DrugID", "drug_id", "drug"],
        required=False,
        name=f"{view_name} id column",
    )
    if id_col is None:
        id_col = df.columns[0]
    ids = _norm_cid(df[id_col]).tolist()
    mat = df.drop(columns=[id_col]).apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32)
    keep = ~pd.Series(ids).duplicated(keep="first").values
    keep = keep & np.asarray([int(c) != 0 for c in ids], dtype=bool)
    ids = [int(c) for c, k0 in zip(ids, keep) if k0]
    mat = mat[keep]
    if mat.shape[1] == 0:
        raise RuntimeError(f"{view_name} has no numeric feature columns")
    print(f"[drug-view] {view_name}: ids={len(ids)}, feat_dim={mat.shape[1]}, id_col={id_col}")
    return ids, mat


def _select_by_ids(ids: List[int], mat: np.ndarray, ordered_ids: List[int]) -> np.ndarray:
    idx = {int(c): i for i, c in enumerate(ids)}
    return np.stack([mat[idx[int(c)]] for c in ordered_ids], axis=0).astype(np.float32)


def _load_drug_name_map(data_dir: Path):
    name_to_cid = {}
    info_path = _find_file(
        data_dir,
        ["drug_info.csv", "Drug_info.csv", "drug.csv", "drug_smiles.csv", "Drug_smiles.csv"],
        required=False,
    )
    if info_path is None:
        print("[drug-info] not found; drug labels should be numeric CID/DrugID.")
        return name_to_cid

    info = _read_csv_auto(info_path)
    cid_col = _pick_col(
        info,
        ["CID", "cid", "PubChem_CID", "pubchem_cid", "PubChemCID", "DrugID", "drug_id"],
        required=False,
        name="drug info CID column",
    )
    if cid_col is None:
        cid_col = info.columns[0]
    cids = _norm_cid(info[cid_col])

    name_cols = []
    for cand in ["DRUG_NAME", "drug_name", "DrugName", "drug", "Drug", "Name", "name"]:
        col = _pick_col(info, [cand], required=False)
        if col is not None and col not in name_cols:
            name_cols.append(col)
    for col in name_cols:
        for n, c in zip(info[col].astype(str).str.strip(), cids):
            if n and int(c) != 0:
                name_to_cid[n] = int(c)
    print(f"[drug-info] {info_path.name}: name_cols={name_cols}, mapped_names={len(name_to_cid)}")
    return name_to_cid


def _detect_ic50_columns(lab: pd.DataFrame):
    cell_col = _pick_col(
        lab,
        ["cell_line", "cell_name", "CellLine", "CellLineName", "CELL_LINE_NAME", "Cell Name", "ModelID", "DepMap_ID"],
        required=False,
        name="ic50 cell column",
    )
    if cell_col is None:
        cell_col = lab.columns[0]

    drug_col = _pick_col(
        lab,
        ["drug", "Drug", "cid", "CID", "PubChem_CID", "pubchem_cid", "DrugID", "drug_id", "DRUG_NAME", "drug_name"],
        required=False,
        name="ic50 drug column",
    )
    if drug_col is None:
        drug_col = [c for c in lab.columns if c != cell_col][0]

    y_col = _pick_col(
        lab,
        ["IC50", "ic50", "LN_IC50", "ln_ic50", "AUC", "auc", "label", "y", "response"],
        required=False,
        name="ic50 response column",
    )
    if y_col is None:
        numeric_scores = []
        for c in lab.columns:
            if c in [cell_col, drug_col]:
                continue
            numeric_scores.append((pd.to_numeric(lab[c], errors="coerce").notna().mean(), c))
        numeric_scores.sort(reverse=True)
        if not numeric_scores or numeric_scores[0][0] <= 0.5:
            raise RuntimeError("Cannot detect response column in ic50.csv")
        y_col = numeric_scores[0][1]
    print(f"[ic50] columns: cell={cell_col}, drug={drug_col}, y={y_col}")
    return cell_col, drug_col, y_col


def _map_drug_value(v, name_to_cid: dict) -> int:
    if isinstance(v, (int, float, np.integer, np.floating)):
        try:
            return int(v)
        except Exception:
            return 0
    s = str(v).strip()
    if re.fullmatch(r"\d+(\.0+)?", s):
        return int(float(s))
    return int(name_to_cid.get(s, 0))


def multiomics_data(data_dir="./data_input", pca_dim: int = PCA_D):
    t0 = time.time()
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir does not exist: {data_dir}")
    print(f"[info] Loading Direct-3View DRP data from {data_dir.resolve()} ...")

    f_gep = _find_file(data_dir, ["GEP.csv", "gep.csv", "expression.csv", "EXP.csv"], required=True)
    f_cnv = _find_file(data_dir, ["CNV.csv", "cnv.csv", "copy_number.csv", "copy.csv"], required=True)
    f_mut = _find_file(
        data_dir,
        ["MUT.csv", "mut.csv", "mutation.csv", "Mutation.csv", "SomaticMutation.csv", "OmicsSomaticMutations.csv"],
        required=True,
    )
    f_morgan = _find_file(data_dir, ["drug_fingerprints.csv", "drug_fingerprint.csv", "fingerprint.csv"], required=True)
    f_pubchem = _find_file(data_dir, ["drug_pubchem.csv", "drug_pubchem_fingerprints.csv", "pubchem_fingerprints.csv", "PubChem.csv"], required=True)
    f_espf = _find_file(data_dir, ["drug_espf.csv", "drug_espf_fingerprints.csv", "espf_fingerprints.csv", "ESPF.csv"], required=True)
    f_ic50 = _find_file(data_dir, ["ic50.csv", "IC50.csv", "response.csv", "drug_response.csv"], required=True)

    # Cell views
    gep_df, gep_col = _read_cell_view(f_gep, "GEP")
    cnv_df, cnv_col = _read_cell_view(f_cnv, "CNV")
    mut_df, mut_col = _read_cell_view(f_mut, "MUT")

    order_path = _find_file(data_dir, ["cell_line_order.csv", "cell_order.csv"], required=False)
    if order_path is not None:
        order = _read_csv_auto(order_path)
        target_cells = [_norm_cell_value(x) for x in order[order.columns[0]].astype(str).tolist()]
        target_cells = [c for c in target_cells if c]
        cell_ids = [c for c in target_cells if c in gep_df.index and c in cnv_df.index and c in mut_df.index]
        print(f"[cell-align] order={len(target_cells)}, kept_GEP_CNV_MUT={len(cell_ids)}")
    else:
        cell_ids = sorted(set(gep_df.index) & set(cnv_df.index) & set(mut_df.index))
        print(f"[cell-align] kept common GEP/CNV/MUT cells={len(cell_ids)}")
    if not cell_ids:
        raise RuntimeError("No common cells among GEP, CNV and MUT.")

    gep_raw = _extract_cell_matrix(gep_df, gep_col, cell_ids, "GEP")
    cnv_raw = _extract_cell_matrix(cnv_df, cnv_col, cell_ids, "CNV")
    mut_raw = _extract_cell_matrix(mut_df, mut_col, cell_ids, "MUT")

    cell_gep = _pca_zscore(gep_raw, pca_dim, name="GEP")
    cell_cnv = _pca_zscore(cnv_raw, pca_dim, name="CNV")
    cell_mut = _pca_zscore(mut_raw, pca_dim, name="MUT")

    # Drug views
    morgan_ids, morgan_raw = _read_drug_feature(f_morgan, "Morgan fingerprint")
    pubchem_ids, pubchem_raw = _read_drug_feature(f_pubchem, "PubChem fingerprint")
    espf_ids, espf_raw = _read_drug_feature(f_espf, "ESPF fingerprint")
    drug_ids = sorted(set(morgan_ids) & set(pubchem_ids) & set(espf_ids))
    if not drug_ids:
        raise RuntimeError("Drug intersection among Morgan/PubChem/ESPF is empty.")
    print(f"[drug-align] kept common drugs={len(drug_ids)}")

    morgan_take = _select_by_ids(morgan_ids, morgan_raw, drug_ids)
    pubchem_take = _select_by_ids(pubchem_ids, pubchem_raw, drug_ids)
    espf_take = _select_by_ids(espf_ids, espf_raw, drug_ids)

    drug_morgan = _pca_zscore(morgan_take, pca_dim, name="Morgan")
    drug_pubchem = _pca_zscore(pubchem_take, pca_dim, name="PubChem")
    drug_espf = _pca_zscore(espf_take, pca_dim, name="ESPF")

    # Labels
    name_to_cid = _load_drug_name_map(data_dir)
    lab = _read_csv_auto(f_ic50)
    lab_cell_col, lab_drug_col, lab_y_col = _detect_ic50_columns(lab)
    lab["cell_id"] = _norm_cell_id(lab[lab_cell_col])
    lab["cid_norm"] = lab[lab_drug_col].apply(lambda v: _map_drug_value(v, name_to_cid))
    lab["y"] = pd.to_numeric(lab[lab_y_col], errors="coerce")
    lab = lab[(lab["cell_id"].isin(cell_ids)) & (lab["cid_norm"].isin(drug_ids))].dropna(subset=["y"]).copy()

    cell2i = {c: i for i, c in enumerate(cell_ids)}
    drug2i = {d: i for i, d in enumerate(drug_ids)}
    pairs = np.array(
        [[cell2i[c], drug2i[d], y] for c, d, y in zip(lab["cell_id"], lab["cid_norm"], lab["y"])],
        dtype=np.float32,
    )
    if pairs.shape[0] == 0:
        raise RuntimeError("No valid IC50 samples after filtering by aligned cells/drugs.")

    print(
        f"[data] cells={len(cell_ids)}, drugs={len(drug_ids)}, samples={len(pairs)}, "
        f"cell_dims={cell_gep.shape[1]}/{cell_cnv.shape[1]}/{cell_mut.shape[1]}, "
        f"drug_dims={drug_morgan.shape[1]}/{drug_pubchem.shape[1]}/{drug_espf.shape[1]}, "
        f"time={time.time() - t0:.1f}s"
    )

    return (
        torch.from_numpy(cell_gep.astype(np.float32)),
        torch.from_numpy(cell_cnv.astype(np.float32)),
        torch.from_numpy(cell_mut.astype(np.float32)),
        torch.from_numpy(drug_morgan.astype(np.float32)),
        torch.from_numpy(drug_pubchem.astype(np.float32)),
        torch.from_numpy(drug_espf.astype(np.float32)),
        drug_ids,
        torch.from_numpy(pairs.astype(np.float32)),
    )
