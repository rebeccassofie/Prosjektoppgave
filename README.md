# Prior austenite grain (PAG) boundary segmentation from EBSD data

Code for the project thesis *Prior Austenite Grain Reconstruction in Low-Carbon Martensitic Steels using Machine Learning* (NTNU, autumn 2026).

A U-Net++ with a ResNet18 encoder (pretrained on ImageNet) is trained to predict PAG boundaries in EBSD maps of a low-carbon martensitic steel. The ground truth is PAG reconstructions made with MTEX. Four input types are compared: IQ, ADP, MIS (largest misorientation to the four nearest neighbours) and MIS+ADP.

## Requirements

Python 3 with `torch`, `segmentation-models-pytorch`, `albumentations`, `orix`, `numpy`, `scipy`, `scikit-image`, `matplotlib` and `pillow`. `orix` is only needed for step 1.

## Data layout

```
datasets/raw/PGs/<sample>/<location>/[<mag>/]*.mat          MTEX reconstructions (parent grain IDs)
datasets/raw/SDA/<sample>/<location>/x*_processed/*.npy     IQ (*iq_sdan*) and ADP (*adp_1Dsig*) maps
datasets/raw/orientation_maps/<sample>/<location>/          euler_angles(rad).npy and phases.npy
datasets/raw/orientation_features/mis/                      MIS maps (made by step 1)
datasets/cropped/                                           PGs/, SDA/, orientation/, PGs_full/, SDA_full/ (made by step 2)
```

A map is named `<sample>_<location>_<magnification>`, for example `1_midt_x100`. The raw data are not included in the repository.

## How to run

All commands are run from the project root.

**1. Misorientation maps:** calculates MIS from the Euler angles of every scan (cubic symmetry, divided by 62.8°).
```bash
python -m scripts.make_orientation_features
```

**2. Crops:** aligns the MTEX labels with the IQ/ADP maps, fills unindexed pixels with the nearest grain, merges regions smaller than 50 px, makes the boundary masks and cuts everything (masks, IQ, ADP, MIS) into 128 × 128 crops. It also saves the full-size images in `PGs_full/` and `SDA_full/`.
```bash
python -m scripts.generate_crops
```

**3. Training and evaluation:**
```bash
python -u -m scripts.holdout_cv --modalities iq adp mis mis_adp \
    --test-maps 1_midt_x100 4_indre_x200 --pos-weight 1.0
```
For each input type this
1. runs leave-one-map-out cross-validation over the learning rates in `PARAM_GRID`,
2. trains a final model with the best learning rate on all non-test maps,
3. tests it on the test maps, both per crop and on the whole stitched map,
4. trains the same model on all maps (skip with `--skip-final-all`).

Results are saved in `experiments/holdout_cv/<date>/run<N>/`. The whole-map predictions of the test maps are in `runs/<modality>/final_train/scan_predictions/`. See the docstring at the top of `scripts/holdout_cv.py` for all output files and options. Use `--list-maps` to see the map names.

**Figures:** full-size overview of one map (IQ, ADP, MIS, MTEX reconstruction and ground truth), saved in `figures/full_masks/<map>/`.
```bash
python -m scripts.make_full_mask --list
python -m scripts.make_full_mask --map 1_midt_x100
```

## Code overview

| File | Content |
|---|---|
| `scripts/make_orientation_features.py` | MIS maps from the Euler angles |
| `scripts/generate_crops.py` | Ground truth masks and crops |
| `scripts/holdout_cv.py` | Cross-validation, final models and test evaluation |
| `scripts/make_full_mask.py` | Full-size figures of one map |
| `src/dataset.py` | Dataset, input types and augmentation |
| `src/model.py` | Network (U-Net++, ResNet18 encoder) and device choice |
| `src/train.py` | Training loop, loss, optimizer and learning rate schedule |
| `src/losses.py` | Dice loss and the Dice/BCE weights of each loss |
| `src/evaluate.py` | Boundary F1 (BF1) and Dice |
| `src/predict.py` | Prediction of whole maps (crops stitched together) and scoring |
| `src/history_plots.py` | Learning curves |
| `src/mask_utils.py` | Loading and aligning the MTEX labels, boundary masks, cropping |
| `src/orientation.py` | Loading the Euler angles, calculating MIS and aligning it with IQ/ADP |
| `src/experiment_utils.py` | Run folders |

## Acknowledgements

The EBSD maps and the MTEX reconstructions used as ground truth were provided by Jørgen Sørhaug, SINTEF Industri.
