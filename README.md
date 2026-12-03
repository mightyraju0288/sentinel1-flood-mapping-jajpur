# Sentinel-1 flood mapping: Jajpur, Odisha (2026)

Flood mapping of **Jajpur district, Odisha** for the **August 2026 floods** using **Sentinel-1 SAR** imagery. Three parts:
- **Task I:** choosing and downloading a before-flood and a peak-flood Sentinel-1 scene, with the flood date backed by news reports.
- **Task II:** a classic SAR change-detection pipeline in **ESA SNAP** that produces a flood mask.
- **Task III:** a **deep-learning segmentation model (Residual U-Net)** trained to predict that flood mask from the radar bands.

Course project for **CS F425 Deep Learning** (BITS Pilani, 2026–27 Sem-I), by **Rajat Garg**. This repository contains my district (Jajpur) of the Team 06 project.

| | |
|---|---|
| Before-flood scene | Sentinel-1A IW GRDH, 17 May 2026 (ascending, relative orbit 85) |
| After-flood scene | Sentinel-1D IW GRDH, 19 Aug 2026 (descending, relative orbit 121) |
| Grid | 10 m, UTM 45N (EPSG:32645), 12,688 × 10,831 px |
| Flood mask (Task II) | **204.2 km²** flooded (7.9% of the mapped district) |
| Model (Task III) | ResUNet, 2.01 M parameters: **val IoU 0.869, Dice 0.930** |

![Validation patches: before/after inputs, ground truth and prediction](task3_deep_learning/Model_2_Jajpur_collage.png)

---

## Task I: flood event and scene selection

**Goal:** build a before/after flood image pair for the district from free Sentinel-1 data.
- The **before** image comes from the dry pre-monsoon period (reference date 15 May 2026).
- The **after** image is taken at **peak flooding**, with the date established from news reports rather than chosen arbitrarily.

**Flood event:**
- Heavy rain in the **Baitarani** river basin caused river breaches in Jajpur district, mainly in the Dasarathpur and Bari blocks, and flooded several villages.
- Floods were reported from about **15 to 18 August 2026**, with the peak on 18 August.
- Source: *The Hindu*, ["Floods hit 7.85 lakh people in 6 Odisha districts"](https://www.thehindu.com/news/national/odisha/floods-hit-785-lakh-people-in-6-odisha-districts/article71356782.ece), 18 Aug 2026.

**Search and download** (Copernicus Data Space Ecosystem):
- **Area of interest:** the Jajpur district boundary, uploaded as a zipped shapefile.
- **Filters:** Sentinel-1 → C-SAR → Level-1 **GRD (COG)**, polarisation **VV + VH**, immediate availability.
- **Tile choice:** for each date, the product with the largest overlap with the district.

| | Before flood | After flood (peak) |
|---|---|---|
| Product | `S1A_IW_GRDH_1SDV_20260517T122011_20260517T122040_064557_08219F_DFAD` | `S1D_IW_GRDH_1SDV_20260819T001241_20260819T001306_004187_007ABD_E1BC` |
| Acquisition | 17 May 2026, 12:20 UTC | 19 Aug 2026, 00:12 UTC |
| Satellite / pass | Sentinel-1A, ascending, relative orbit 85 | Sentinel-1D, descending, relative orbit 121 |
| Why this date | Dry season, the acquisition closest to the 15 May reference | First acquisition after the reported 18 Aug peak |

**Other candidates:**
- An 8 May 2026 scene was also considered for the before image.
- A 28 Aug 2026 ascending scene was considered for the after image. It shares the before scene's orbit, but it is ten days after the peak, when the water had started to recede.
- **19 Aug** was kept because it is closest to peak inundation.
- Trade-off: the before and after scenes come from different orbit directions, so hills and buildings show some false change (discussed in Task II).

**Coverage:** the 19 Aug swath misses the eastern ~10% of the district, so all results refer to the 2,595 km² that both dates cover.

---

## Task II: SAR pre-processing and flood mask (`task2_sar_preprocessing/`)

Steps 1–5 run in **ESA SNAP 14** through its Graph Processing Tool (`gpt`), one graph per step (`graphs/`). The same parameters are used for before/after and for VV/VH.

1. **Subset + Apply-Orbit-File**: Sentinel precise orbit (POEORB), strict mode.
2. **Calibration**: digital numbers → Gamma0.
3. **Speckle filter**: Refined Lee, 7×7.
4. **Terrain correction**: Range-Doppler, Copernicus 30 m DEM, 10 m, UTM 45N.
5. **Collocate**: after image resampled onto the before grid.
6. *(notebook)* **dB conversion → change magnitude |After − Before| → K-Means (k = 3), highest-change cluster = flood → morphological cleaning**:
   - 3×3 opening
   - remove blobs < 1 ha
   - 3×3 closing
   - fill holes < 1 ha

| Experiment | Raw flood | After morphology |
|---|---|---|
| **VH, dB** (final mask) | 342.7 km² | **204.2 km²** |
| VV, dB | 329.9 km² | 196.9 km² |
| VH / VV, linear | ≈ 0 km² | 0 km² |

**Additional analyses:**
- **Linear-scale mask** (`T1.ipynb`): in linear scale a few bright point targets dominate K-Means, which is why the dB scale is used.
- **VH OR VV mask** (`T2.ipynb`): 286.9 km².
- **|VH − VV| disagreement map** (`T3.ipynb`): 172.8 km².

Full write-up: [`reports/Task-II_Report_Jajpur.pdf`](reports/Task-II_Report_Jajpur.pdf).

| File | Content |
|---|---|
| `Flood_Data_Preprocessing_speckle_filter.ipynb` | Main pipeline (with outputs) |
| `T1.ipynb`, `T2.ipynb`, `T3.ipynb` | Additional tasks: linear mask, OR mask, difference mask |
| `flood_utils.py` | Shared helpers: SNAP `gpt` runner, raster I/O, K-Means, morphology |
| `graphs/*.xml` | SNAP processing graphs |

## Task III: deep-learning flood mapping (`task3_deep_learning/`)

**Dataset:**
- **Input:** 4 stacked bands [before VV, before VH, after VV, after VH] (dB).
- **Label:** the Task II cleaned VH mask.
- **Patches:** 64 × 64 with 10 px overlap.
- **Kept:** 1,985 of 47,235 candidate locations. A patch is kept only if every raster is ≥ 80% valid (removes no-data / black areas) and ≥ 10% of its pixels are flood (class balance).

**Model and training:**
- **Model:** Residual U-Net: 3 down-samplings (32-64-128), 256-channel bottleneck, encoder–decoder skip connections plus residual shortcuts.
- **Loss:** BCE + soft Dice on valid pixels only.
- **Optimiser:** AdamW (1e-3) with ReduceLROnPlateau.
- **Augmentation:** flips and 90° rotations.
- **Stopping:** early stopping on validation IoU.
- **Split:** spatial-block train/val split (8 × 8 patch blocks), so overlapping neighbouring patches can't leak between train and validation.

| Split | Patches | IoU | Dice |
|---|---|---|---|
| Training | 1,627 | 0.886 | 0.939 |
| Validation | 358 | **0.869** | **0.930** |

- Best epoch: 56 of 60.
- Training and validation losses stay overlapped (no overfitting).
- On all patches: IoU 0.883, Dice 0.938.
- The stitched district map gives **190.9 km²** flooded, within 2.1% of the reference inside the mapped patches.

![Training curves](task3_deep_learning/Model_2_Jajpur_curves.png)

| File | Content |
|---|---|
| `Model_2_Jajpur.ipynb` | Data loading, model, training, evaluation, and a self-contained test cell that predicts patches and stitches the full map `Before20260517_After20260819_mask.tif` |
| `Model_2_Jajpur_weights.pth` | Trained weights, plus normalisation statistics and model config |
| `Model_2_Jajpur_metrics.json`, `_history.csv`, `_curves.png`, `_collage.png` | Results |

## Running it

The Sentinel-1 products, GeoTIFFs and patches are several GB, so they are **not included**. Sentinel-1 GRD data is free from the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/).

**Task II:**
- Install [ESA SNAP](https://step.esa.int/main/download/snap-download/) and `pip install numpy rasterio scipy scikit-learn matplotlib`.
- Set `FLOOD_PROJECT_DIR` to your data folder (and `SNAP_GPT` if SNAP is not in the default location).
- Run the notebooks.

**Task III:**
- `pip install torch numpy rasterio pandas matplotlib`.
- Set `PROJ` in the configuration cell and the test cell to a folder containing `Dataset_II/` (before_VH, before_VV, after_VH, after_VV, mask). Patches are made with the course-provided `make_patches_updated.py`.

## References
- Ronneberger et al., *U-Net*, MICCAI 2015
- Zhang et al., *Road Extraction by Deep Residual U-Net*, IEEE GRSL 2018
- He et al., *Deep Residual Learning*, CVPR 2016
- ESA Copernicus Sentinel-1 data (2026) and the ESA SNAP toolbox
