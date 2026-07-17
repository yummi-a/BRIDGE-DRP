# BRIDGE-DRP: Response-Behavior Distillation and Dual-Path Graph Fusion for Drug Response Prediction

BRIDGE-DRP is a three-stage framework for drug response prediction (DRP). The model is designed to address the mismatch between pairwise response prediction and entity-level graph construction.

The Teacher preserves detailed multi-view information through consensus and discrepancy representations for direct drug response prediction. The Student reorganizes this knowledge into unified cell-line and drug embeddings that are suitable for graph construction. Response-Behavior Neighborhood Distillation (RBND) further transfers Teacher-derived response-behavior relationships into the Student embedding space. Finally, fixed cell-line and drug graphs are constructed from the distilled embeddings, refined with graph attention, and fused with the direct Teacher path for final IC50 prediction.

## Framework Overview

<p align="center">
  <img src="./framework.png" alt="Overview of the BRIDGE-DRP framework" width="95%">
</p>

<p align="center">
  <em>Overview of the BRIDGE-DRP framework.</em>
</p>


---

## 1. Model Architecture

BRIDGE-DRP contains three sequential training stages.

### Stage I: Consensus–Discrepancy Teacher

The Teacher independently encodes three cell-line views and three drug views.

```text
Cell-line views:
GEP + CNV + MUT
        ↓
     sc, pc

Drug views:
Morgan + PubChem + ESPF
        ↓
     sd, pd
```

For each entity, the Teacher learns:

- a consensus representation `s`;
- a discrepancy representation `p`.

The drug response is predicted from:

```text
[sc, pc, sd, pd] → MLP → IC50
```

### Stage II: Unified Student and RBND

The Student reorganizes the multi-view information into one compact representation for each entity:

```text
Cell line → Zc
Drug      → Zd
```

The Student is optimized with:

```text
Label MSE
+ Prediction Distillation
+ Response-Behavior Neighborhood Distillation
```

Response-Behavior Neighborhood Distillation uses the frozen Teacher to predict the complete feature-available cell-line–drug response matrix.

The resulting response profiles are used to define local response-behavior neighborhoods for cell lines and drugs. These neighborhoods are then distilled into `Zc` and `Zd`.

### Stage III: Dual-Path Graph Fusion

The frozen Student embeddings are used to construct two Top-K similarity graphs:

```text
Zc → Cell-line Top-K Graph → GAT → gc
Zd → Drug Top-K Graph      → GAT → gd
```

The final predictor combines two complementary paths:

```text
Direct path: [sc, pc, sd, pd]
Graph path : [gc, gd]
```

The fused representation is used for final response prediction:

```text
[sc, pc, sd, pd, gc, gd] → Fusion MLP → IC50
```

---

## 2. Input Data

All input files should be placed under:

```text
./data_input/
```

### 2.1 Cell-Line Features

The model uses three cell-line views.

#### Gene Expression Profile

Preferred filename:

```text
GEP.csv
```

Supported alternatives:

```text
gep.csv
expression.csv
EXP.csv
```

#### Copy Number Variation

Preferred filename:

```text
CNV.csv
```

Supported alternatives:

```text
cnv.csv
copy_number.csv
copy.csv
```

#### Mutation Features

Preferred filename:

```text
MUT.csv
```

Supported alternatives:

```text
mut.csv
mutation.csv
Mutation.csv
SomaticMutation.csv
OmicsSomaticMutations.csv
```

Only cell lines shared by GEP, CNV, and MUT are retained.

### 2.2 Drug Features

The model uses three drug views.

#### Morgan Fingerprint

Preferred filename:

```text
drug_fingerprints.csv
```

Supported alternatives:

```text
drug_fingerprint.csv
fingerprint.csv
```

#### PubChem Fingerprint

Preferred filename:

```text
drug_pubchem.csv
```

Supported alternatives:

```text
drug_pubchem_fingerprints.csv
pubchem_fingerprints.csv
PubChem.csv
```

#### ESPF Fingerprint

Preferred filename:

```text
drug_espf.csv
```

Supported alternatives:

```text
drug_espf_fingerprints.csv
espf_fingerprints.csv
ESPF.csv
```

Only drugs shared by the Morgan, PubChem, and ESPF files are retained.

### 2.3 Drug Response Labels

Preferred filename:

```text
ic50.csv
```

Supported alternatives:

```text
IC50.csv
response.csv
drug_response.csv
```

The response file should contain:

```text
cell-line identifier
drug identifier
IC50 / LN_IC50 / response value
```

The processed response records are represented as:

```text
[cell_index, drug_index, response]
```

### 2.4 Optional Files

The following files are optional:

```text
cell_line_order.csv
cell_order.csv
drug_info.csv
drug.csv
drug_smiles.csv
```

Their purposes are:

- `cell_line_order.csv` or `cell_order.csv`: specifies the cell-line order;
- `drug_info.csv`, `drug.csv`, or `drug_smiles.csv`: maps drug names to PubChem CIDs.

The current implementation does not use SMILES sequences as model inputs and does not construct molecular graphs from SMILES.

---

## 3. Data Preprocessing

Each feature view is processed independently using:

```text
Missing-value filling
→ StandardScaler
→ PCA
```

The default PCA dimension is:

```text
128
```

The final dataset retains only:

- cell lines shared by GEP, CNV, and MUT;
- drugs shared by Morgan, PubChem, and ESPF;
- response records whose cell-line and drug features are both available.

---

## 4. Dataset Split

The current implementation uses a random 9:1 pairwise holdout:

```text
90% development set
10% test set
```

Ten percent of the development set is further reserved for validation and early stopping.

The effective split is approximately:

```text
Training   ≈ 81%
Validation ≈ 9%
Test       ≈ 10%
```

The default random seed is:

```text
42
```

---

## 5. Project Structure

Recommended project layout:

```text
project/
├── train_cdr_to_z_seed42_quiet.py
├── model_cdr_to_z_graph_residual.py
├── utils_direct_3view.py
├── requirements.txt
├── README.md
├── assets/
│   └── framework.png
└── data_input/
    ├── GEP.csv
    ├── CNV.csv
    ├── MUT.csv
    ├── drug_fingerprints.csv
    ├── drug_pubchem.csv
    ├── drug_espf.csv
    └── ic50.csv
```

---

## 6. Requirements

Recommended environment:

```text
Python >= 3.9
PyTorch
NumPy
Pandas
SciPy
scikit-learn
tqdm
```

Install the dependencies with:

```bash
pip install -r requirements.txt
```

---

## 7. Training

Run the complete three-stage framework with:

```bash
python train_cdr_to_z.py \
  --data_dir ./data_input \
  --out_dir ./output/cdr_to_z_seed42
```

The default configuration is:

```text
seed                 = 42
hidden               = 128
z_dim                = 256
pca_dim              = 128

teacher_epochs       = 200
student_epochs       = 200
graph_epochs         = 200

teacher_lr           = 1e-4
student_lr           = 1e-4
graph_lr             = 1e-4

alpha_kd             = 1.0
lambda_rbnd          = 0.01

behavior_top_k       = 10
behavior_negatives   = 10
behavior_temperature = 0.2

top_k                = 10
graph_dim            = 128
graph_layers         = 1
gat_heads            = 4
```

The seed can also be specified explicitly:

```bash
python train_cdr_to_z_seed42_quiet.py \
  --data_dir ./data_input \
  --out_dir ./output/cdr_to_z_seed42 \
  --seed 42
```

---

## 8. Terminal Output

During training, the terminal only displays three progress bars:

```text
Stage 1/3  Teacher
Stage 2/3  Student + RBND
Stage 3/3  Dual-Path Fusion
```

After training, only the final Full Model result is printed:

```text
Dual-Path Fusion (Full Model)    RMSE=0.8901 MAE=0.6547 PCC=0.9472 R2=0.8969
```

Minor numerical differences may occur across hardware and software environments.

---

## 9. Output Files

Results are saved under:

```text
./output/cdr_to_z_seed42/
```

### `metrics_random_9_1.csv`

This file stores the test results of:

```text
CDR Teacher
Distilled-Z + RBND
Dual-Path Fusion (Full Model)
```

Only the Full Model result is printed in the terminal, but all three results are retained in the CSV file.

### `random_split_seed42/split.npz`

This file stores:

```text
train_idx
val_idx
test_idx
```

### Checkpoints

The best checkpoint from each training stage is saved in the output directory.

---

## 10. Evaluation Metrics

The model is evaluated using:

```text
RMSE
MAE
PCC
R²
```

- **RMSE** measures the square-root mean prediction error and is more sensitive to large errors.
- **MAE** measures the average absolute prediction error.
- **PCC** measures the linear correlation between predicted and observed responses.
- **R²** measures the proportion of response variance explained by the model.

---

## 11. Notes

1. The current implementation uses random pairwise holdout evaluation.
2. The RBND response-behavior matrix is generated internally by the frozen Teacher.
3. No external response matrix file is required.
4. The cell-line and drug Top-K graphs are constructed from the cosine similarity of `Zc` and `Zd`.
5. Graph topology remains fixed during Stage III training.
6. The current implementation does not use pathway data, protein data, pathology images, SMILES encoders, or external graph files.
