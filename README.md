# GraphTrackerNet

Code for the paper **"GraphTrackerNet: A Lightweight Tumour-Centric Graph Neural Network for Tumour Localisation Across Heterogeneous MRI Modalities"** (J. Mujawar and R. R. Rathod, submitted to *Biomedical Signal Processing and Control*).

GraphTrackerNet is a two-stage network for 2D tumour localisation in MRI. A convolutional encoder first predicts a coarse tumour centre and radius from a heatmap. A tumour-centric graph is then built around this estimate: 4 boundary nodes, 4 peri-tumoural nodes and 4 outer-context nodes. The graph refines the centroid with graph convolution, proximity-aware node weighting and channel attention. A second head forecasts the next-frame centroid on cine-MRI. No ground-truth information is used at inference.

The repository contains the complete experimental pipeline used for the paper: data preparation, patient-level splits, training of GraphTrackerNet and four image-based baselines (CNN, ResNet-18, SwinUNETR, nnU-Net/DynUNet), ablations, cross-dataset and external validation, the TrackRAD2025 tracking protocol, efficiency measurements, statistics, figures and tables.

## Installation

```bash
git clone <this repository>
cd <repository folder>
pip install -r requirements.txt
```

Python 3.10 or later and PyTorch 2.1 or later are needed, and a CUDA GPU is strongly recommended. PyTorch Geometric is not required, because graphs are handled as small dense matrices.

To check the installation on tiny synthetic data (a few minutes on a CPU; the numbers it produces are meaningless):

```bash
bash tools/smoke_test.sh
```

## Data

The datasets are public but cannot be redistributed, so download them from their official sources:

| Dataset | Use | Source |
|---|---|---|
| BraTS2020 (FLAIR + segmentation) | training and testing | BraTS 2020 challenge (CBICA/IPP portal) |
| TrackRAD2025 labelled training set | training and testing (cine-MRI) | trackrad2025.grand-challenge.org |
| UCSF-PDGM (FLAIR + tumour segmentation) | external test cohort only | The Cancer Imaging Archive |

Convert each dataset into one image stack and one tumour mask per patient:

```bash
# BraTS2020
python tools/rebuild_dataset.py \
  --images "Datasets/raw/BraTS2020/MICCAI_BraTS2020_TrainingData/*/*_flair.nii*" \
  --masks  "{dir}/{case}_seg.nii*"

# TrackRAD2025 (frames are on the last array axis of the raw files)
python tools/rebuild_dataset.py --pid-from folder --time-axis 2 \
  --images "Datasets/raw/trackrad2025_labeled/*/images/*.mha" \
  --masks  "Datasets/raw/trackrad2025_labeled/{pid}/targets/*.mha"

python tools/check_data.py        # optional: checks shapes, spacing and the frame axis
```

Both commands write to `Datasets/processed_labelled_dataset/`. To use another location, set `GTN_DATA_ROOT`. All outputs go to `outputs/`, or to the folder set in `GTN_WORK_ROOT`.

## Running the experiments

`bash run_all.sh` runs every step in order. Each step skips work that has already finished, so the pipeline can be stopped and restarted.

| Step | Script | What it does |
|---|---|---|
| 1 | `00_check_environment.py` | Records hardware and software versions and checks the data paths |
| 2 | `01_build_cache.py` | Normalises and resizes frames, removes tumour-free frames, audits labels |
| 3 | `02_make_splits.py` | Patient-level 70/10/20 split for BraTS; 5-fold patient-level cross-validation for TrackRAD2025 |
| 4 | `10_tune_hyperparameters.py` | Learning-rate and batch-size search for every model on the validation set |
| 5 | `11_train_main.py` | Trains all models on both datasets (5 seeds or folds) and evaluates on the test patients |
| 6 | `12_main_results.py` | Main results, significance tests, forecasting and oracle-anchor analysis |
| 7 | `20_ablation_graph.py` | Graph layout, radii, depth, connectivity, attention, weighting and loss weight |
| 8 | `30_cross_dataset.py` | Zero-shot transfer, strong augmentation and few-shot fine-tuning |
| 9 | `31_prepare_external.py` | Converts UCSF-PDGM; then run `01`, `tools/reorient_cache.py` and `02` |
| 10 | `32_external_validation.py` | Evaluates the trained models on UCSF-PDGM |
| 11 | `33_domain_gap.py` | Intensity and tumour-size distributions, t-SNE of embeddings |
| 12 | `34_stratified_errors.py` | Error by tumour size, distance to the border and contrast |
| 13 | `35_tracking_protocol.py` | TrackRAD2025 with the first-frame outline given (first-frame anchor, online tracking, static reference) |
| 14 | `40_node_masking.py`, `41_channel_importance.py` | Node-masking and channel-attention analysis |
| 15 | `50_efficiency.py` | End-to-end parameters, GPU and CPU latency, memory |
| 16 | `60_figures.py`, `61_qualitative.py` | All figures (PNG at 600 dpi and PDF) |
| 17 | `70_make_tables.py`, `71_make_paper_macros.py` | All tables (CSV and LaTeX) and `outputs/RESULTS_SUMMARY.md` |

UCSF-PDGM example (step 9):

```bash
python 31_prepare_external.py --name UCSF_PDGM --source BraTS --external \
  --images "Datasets/UCSF-PDGM/*/*_FLAIR.nii.gz" \
  --masks "{dir}/{case}_tumor_segmentation.nii.gz" --out Datasets/external/UCSF_PDGM
python 01_build_cache.py --datasets UCSF_PDGM
python tools/reorient_cache.py --dataset UCSF_PDGM --reference BraTS
python 02_make_splits.py
```

Useful options:

```bash
python 11_train_main.py --datasets TRACKRAD --models D_Full nnUNet --seeds 0
python 20_ablation_graph.py --datasets BraTS --max-train-patients 50
```

All settings (image size, epochs, learning rate, loss weights, seeds, number of folds) are in `config.py`.

## Model names

| Name | Meaning |
|---|---|
| `CNN` | GraphTrackerNet encoder with global pooling and regression heads, no graph |
| `ResNet18` | MONAI ResNet-18 regressor |
| `SwinUNETR` | MONAI SwinUNETR encoder with a regression head |
| `nnUNet` | MONAI DynUNet (nnU-Net architecture) trained for segmentation; the centroid of the predicted mask is used |
| `A_GNN` | Tumour-centric graph only |
| `B_CA` | Graph and channel attention |
| `C_NW` | Graph and proximity-aware node weighting |
| `D_Full` | GraphTrackerNet (graph, channel attention and node weighting) |

## Output structure

```
outputs/
  cache/<dataset>/<pid>/      resized frames, masks and per-frame metadata
  splits/<dataset>.json       train / val / test patient ids
  results/runs/<exp>/<dataset>/<model>/seed<k>/
                              best.pt, history.csv, run.json, pred_<dataset>.csv.gz
  results/*.csv               per-seed metrics of every experiment
  tables/*.csv, *.tex         all tables
  figures/                    all figures
  RESULTS_SUMMARY.md          summary of all results
```

## Citation

If you use this code, please cite the paper (full reference to be added after publication).

## License

MIT License (see `LICENSE`). The datasets are subject to their own licences and terms of use.
