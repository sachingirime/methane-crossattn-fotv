<div align="center">

# Multi-Modal Methane Detection and Quantification via Cross-attention Fusion and Physics-Informed Fractional-Order Adversarial Learning

**[Sachin Giri](https://github.com/sachingirime), YangQuan Chen**

University of California, Merced

**23rd IFAC World Congress (IFAC WC) 2026**, Busan, Republic of Korea

[![Paper](https://img.shields.io/badge/Paper-IFAC%20WC%202026%20preprint-blue)](https://skoge.folk.ntnu.no/prost/proceedings/ifac2026_IFACWC26_preprints/files/3155.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-STARCOP%20(Zenodo)-2C7BB6)](https://zenodo.org/records/7863343)
[![Model](https://img.shields.io/badge/Model-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/models/sachingiri348/multi-modal-methane-detection)
[![Hugging Face](https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/girisachin248/methane-crossattn-fotv)
[![Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1-SZ2-53LfJfedA0llUpzET4QVIcKc1zn?usp=sharing)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

<p align="center">
  <img src="assets/architecture.png" width="80%" alt="Multi-modal architecture"/>
  <br/><em>AVIRIS-NG and WorldView-3 streams are fused by bi-directional cross-attention. Each sensor's input is then rebuilt through the Beer–Lambert law, using its own background estimator.</em>
</p>

## Abstract

We propose a novel multi-modal adversarial framework for methane detection and quantification, fusing Airborne Visible InfraRed Imaging Spectrometer - Next Generation (AVIRIS-NG) with WorldView-3 satellite data. Our architecture utilizes parallel convolutional-transformer encoders linked by a bi-directional Cross-Attention Fusion module. To ensure physical consistency, we enforce radiative transfer constraints and a Fractional-Order Total Variation (FOTV) regularizer. The model generates methane enhancement maps, enabling flux estimation via Integrated Mass Enhancement (IME) and interpolated ERA5 wind fields. Qualitative Explainable AI (XAI) analysis confirms the model learns robust spectral-spatial features, overcoming single-sensor limitations. The proposed method is quantitatively compared with existing State of the art models for methane detection.

## Method

- **Inputs.** Five AVIRIS-NG SWIR bands (2004 to 2360 nm) and seven simulated WorldView-3 SWIR bands (SWIR2 to SWIR8, 1570 to 2330 nm) from STARCOP. Each stream also gets the weighted mag1c matched filter, scaled by 0.2. Tiles are 128 × 128.
- **Generator.** One convolutional encoder and one 4-layer Transformer per sensor, each producing 64 × 64 × 64 tokens. A bi-directional cross-attention block lets each modality query the other, and the fused tokens are decoded to a plume map.
- **Physics losses.** Each sensor $k$ has its own Beer–Lambert reconstruction, $\hat X_k = \hat B_k \odot \exp(-\hat A \odot \kappa_k)$, with the methane absorption $\kappa_k$ fixed. A steady-state reaction–diffusion residual is computed inside the plume.
- **FOTV regularizer.** A Grünwald–Letnikov fractional gradient of order α = 1.2 with kernel length K = 7. It favours smooth, diffuse plume edges over the staircasing that integer-order TV produces.

$$
\mathcal{L}_{total} = 2\,\mathcal{L}_{bce} + 3\,\mathcal{L}_{dice} + 10^{-3}\mathcal{L}_{adv} + 0.3\,(\mathcal{L}_{recon,A} + \mathcal{L}_{recon,W}) + 0.2\,\mathcal{L}_{PDE} + 0.05\,\mathcal{L}_{FOTV}
$$

## Results

### Detection

STARCOP test set (342 tiles). Values are copied from Table 2 of the paper. Baseline and HyperSTARCOP values are as published by STARCOP.

| Model | F1s ↑ | F1w ↑ | FPR ↓ | AUPRC ↑ |
|:---|:---:|:---:|:---:|:---:|
| Baseline (mag1c+morpho) | 67.45 | 39.95 | 75.43 | N/A |
| HyperSTARCOP (mag1c) | 74.15 | 47.57 | 52.11 | 49.41 |
| HyperSTARCOP (mag1c+rgb) | 81.96 | 43.42 | 43.66 | 51.99 |
| Single-Mod. (AVIRIS-NG) | 100.00 | 93.52 | 11.43 | 62.42 |
| Multi-Mod. (w/o FOTV) | 98.25 | 91.67 | 4.00 | 73.84 |
| Multi-Mod. (Full) | 98.25 | 89.81 | 3.43 | 76.68 |

Strong plumes: > 1000 kg/h. Weak plumes: ≤ 1000 kg/h. FPR is the tile-level false positive rate on plume-free tiles. The generator needs 52.54 GFLOPs per 128 × 128 tile.

<p align="center">
  <img src="assets/xai_gradcam.jpg" width="100%" alt="Grad-CAM"/>
  <br/><em>Grad-CAM for a compact source (top) and an extended plume (bottom). Columns 4 and 5 show the AVIRIS-NG and WorldView-3 branches. Column 6 is after fusion, and column 7 is after fusion in the model trained without FOTV.</em>
</p>

### Quantification (updated)

The model's plume mask, with no extra thresholding, is used for an IME flux estimate following Varon *et al.* (2018), Eqs. 7, 8, 11 and 12. The column enhancement ΔΩ comes from the retrieved mag1c product inside the mask, and the wind is ERA5 U<sub>10</sub>. These numbers update the quantification in the conference paper, which reported r = 0.60 using a fixed 500 ppm·m enhancement. See [`ime_quantification.ipynb`](ime_quantification.ipynb).

The comparison uses the 155 detected test plumes that have a STARCOP emission estimate (`qplume`, an IME estimate with HRRR winds). It therefore measures agreement with an independent estimate, not accuracy against metered releases.

| Estimator | Pearson r | Spearman ρ | R² | Median Q / Q<sub>STARCOP</sub> |
|:---|:---:|:---:|:---:|:---:|
| Paper version: probability × 500 ppm·m, U<sub>eff</sub> = exp(0.8 ln U<sub>10</sub> + 0.6) | 0.601 | 0.250 | −0.155 | 0.29 |
| IME, U<sub>eff</sub> = U<sub>10</sub> | 0.780 | 0.786 | −2.295 | 1.33 |
| IME, U<sub>eff</sub> = 0.9 ln U<sub>10</sub> + 0.6 (Varon 2018) | 0.760 | 0.706 | 0.491 | 0.55 |
| IME, U<sub>eff</sub> = 1.1 ln U<sub>10</sub> + 0.6 (Varon 2018) | 0.763 | 0.711 | 0.493 | 0.64 |

<p align="center">
  <img src="assets/ime_quantification.jpg" width="55%" alt="IME quantification"/>
  <br/><em>ΔΩ from mag1c inside the model's plume mask over a WorldView-3 SWIR false-colour background, with the ERA5 wind vector. The IME estimate is 6623 kg/h; STARCOP's estimate for the same plume is 5526 kg/h.</em>
</p>

## Usage

This repository holds the evaluation notebook linked in the paper and the updated quantification notebook, both with their saved outputs. Training code is not included.

```bash
pip install -r requirements.txt
```

1. Download the [STARCOP dataset](https://zenodo.org/records/7863343) (`STARCOP_test/` and `test.csv`). In `multimodal_eval.ipynb`, point `TEST_ROOTS` and `TEST_CSV_PATH` in each cell's `Config` to your copy; the notebook uses `/hdd/starcop`. In `ime_quantification.ipynb`, replace `/path/to/starcop`.
2. Download the checkpoints from [Kaggle Models](https://www.kaggle.com/models/sachingiri348/multi-modal-methane-detection) or [Hugging Face](https://huggingface.co/girisachin248/methane-crossattn-fotv) and place them next to the notebooks:
   - `multimodal_fotv_a_1.2_w_0.05_generator_optimized_v2.pth` for Multi-Mod. (Full)
   - `multimodal_generator_optimized_v2.pth` for Multi-Mod. (w/o FOTV)
3. Run the notebooks:

| Notebook | Output |
|---|---|
| [`multimodal_eval.ipynb`](multimodal_eval.ipynb) ([Colab](https://colab.research.google.com/drive/1-SZ2-53LfJfedA0llUpzET4QVIcKc1zn?usp=sharing)) | Table 2 rows for both multi-modal models, GFLOPs and parameter count, side-by-side plume maps |
| [`ime_quantification.ipynb`](ime_quantification.ipynb) | Quantification table and figure above |

`data/era5_test_tiles_wind.csv` holds the ERA5 10 m wind (u, v, speed, direction) for each of the 342 test tiles. Each value is interpolated in time to the flight overpass from hourly ERA5 reanalysis (Hersbach *et al.*, 2020; Copernicus Climate Change Service).

## Notes on reproducing

- We re-ran `multimodal_eval.ipynb` on the released checkpoints, and both multi-modal rows of Table 2 reproduce exactly.
- **F1s / F1w are detection rates.** The paper's caption calls them tile-level F1. The code reports the fraction of plume tiles with more than 10 predicted pixels and at least 1 pixel of overlap with the label.
- **Checkpoint selection.** Both checkpoints were saved at the epoch with the highest IoU on the STARCOP test split (epoch 59 without FOTV, epoch 49 for the full model). STARCOP has no separate validation split.
- **Parameter count.** The paper's 1.58M parameters count all three training networks: generator 1,405,697, background estimators 6,604, discriminator 166,625. Inference uses only the generator, which has 1.41M parameters.

## Citation

```bibtex
@inproceedings{giri2026multimodal,
  title     = {Multi-Modal Methane Detection and Quantification via Cross-attention Fusion and Physics-Informed Fractional-Order Adversarial Learning},
  author    = {Giri, Sachin and Chen, YangQuan},
  booktitle = {Preprints of the 23rd IFAC World Congress},
  address   = {Busan, Republic of Korea},
  pages     = {8928--8933},
  year      = {2026},
  url       = {https://skoge.folk.ntnu.no/prost/proceedings/ifac2026_IFACWC26_preprints/files/3155.pdf}
}
```

## Acknowledgements

This work was supported by the **Center for Methane Emission Research and Innovation (CMERI)**, funded by the University of California, Merced Climate Action Seed Funds grant ([methane.ucmerced.edu](https://methane.ucmerced.edu)). YQC was also funded in part by FY23 and FY25 workforce development grants from the US Department of Energy, Office of Environmental Management (MSIPP Award TOA 657367 and TOA 800002208).

The AVIRIS-NG and simulated WorldView-3 tiles, labels, mag1c products, emission estimates and evaluation protocol come from **[STARCOP](https://github.com/spaceml-org/STARCOP)** (Růžička *et al.*, *Scientific Reports* 13, 19999, 2023). The metric helper functions in the evaluation notebook follow STARCOP's `metrics.py`. Wind data: ERA5 hourly reanalysis, Copernicus Climate Change Service (C3S) Climate Data Store.
