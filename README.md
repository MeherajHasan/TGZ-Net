<div align="center">

# TGZ-Net

**Transformer-Guided Size-Adaptive Zoom in a Hybrid Transformer-CNN Network for Cross-Center Polyp Segmentation**

![Python](https://img.shields.io/badge/Python-3.10%2B-0f4a96)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-d62f30)
![Parameters](https://img.shields.io/badge/Parameters-23.06%20M-0f4a96)
![Task](https://img.shields.io/badge/Task-Polyp%20segmentation-4a4a4a)
[![License](https://img.shields.io/badge/License-Apache%202.0-4a4a4a)](LICENSE)

[Overview](#overview) |
[Results](#results) |
[Code structure](#code-structure) |
[Installation](#installation) |
[Data](#data) |
[Training](#training) |
[Evaluation](#evaluation) |
[Tables and figures](#tables-and-figures)

</div>

![Architecture of TGZ-Net](assets/architecture.png)

## Overview

Networks for polyp segmentation often lose accuracy on images from other hospitals, where polyps can be much smaller than those seen in
training. TGZ-Net reduces this gap at inference: one branch finds the polyp and decides how strongly it is enlarged for the other branch.

1. **Transformer branch.** A truncated PVT-v2-B2 encoder with an EMCAD decoder segments the frame.
2. **Guided zoom.** The predicted mask sets the magnification for each image axis, `M = clip(0.8 / w, 1, 2)`, where `w` is the share of the axis
   covered by the polyp and its margin. The warp keeps the full field of view and can be inverted.
3. **Convolutional branch.** A ConvNeXt-Femto encoder with its own EMCAD decoder segments the zoomed frame. Its output is mapped back.
4. **Fusion.** The logits of both branches are added to form the final mask.

The zoom has **no learnable parameters**, is **not used in training**, and can also be added to other trained networks.

## Results

Mean Dice over the unseen sets. Average of three seeds, test input of 384 x 384 pixels.

| Network | Parameters (millions) | Protocol A, nine unseen sets | Protocol B, eight unseen sets | PolypDB, Protocol A | PolypDB, Protocol B |
|---|:---:|:---:|:---:|:---:|:---:|
| UNet | 31.04 | 0.6050 | 0.6510 | 0.8063 | 0.8379 |
| UNet++ | 9.16 | 0.5982 | 0.6366 | 0.7860 | 0.8242 |
| PraNet | 32.55 | 0.7342 | 0.7649 | 0.8683 | 0.8853 |
| CFANet | 25.83 | 0.7051 | 0.7523 | 0.8519 | 0.8711 |
| MEGANet | 29.27 | 0.7327 | 0.7655 | 0.8754 | 0.8891 |
| SegFormer-B0 | 3.71 | 0.7549 | 0.7688 | 0.8670 | 0.8812 |
| EMCAD-B0 | 3.92 | 0.7666 | 0.7858 | 0.8877 | 0.8983 |
| PVT-CASCADE | 35.27 | 0.7993 | 0.8111 | 0.9000 | 0.9089 |
| EMCAD-B2 | 26.76 | 0.8025 | 0.8128 | 0.9017 | 0.9101 |
| Polyp-PVT | 25.11 | 0.8031 | 0.8086 | 0.9028 | 0.9090 |
| Polyp-PVT (our augmentation) | 25.11 | 0.8215 | 0.8226 | 0.9074 | 0.9101 |
| EMCAD-B2 (our augmentation) | 26.76 | 0.8244 | 0.8256 | 0.9094 | 0.9134 |
| EMCAD-B2 (full training strategy) | 26.76 | 0.8271 | 0.8266 | 0.9091 | 0.9124 |
| Dual network without the zoom | 23.06 | 0.8326 | 0.8324 | 0.9097 | 0.9145 |
| **TGZ-Net** | **23.06** | **0.8388** | **0.8381** | **0.9129** | **0.9184** |

On polyps below 1% of the image, TGZ-Net reaches a Dice of 0.6646 (Protocol A) and 0.6872 (Protocol B). The strongest baseline reaches 0.6328
and 0.6591.

**How to read the table**
- All networks were retrained in one common setup, not with their original recipes.
- *Our augmentation*: strong augmentation and weight averaging. *Full training strategy*: also style perturbation and the signed-distance head.
- Some design choices of TGZ-Net were made with results on the unseen sets visible. PolypDB is therefore a separate final test: 1000 white light
  frames, evaluated once with unchanged networks.
- On the two small additional parts of PolypDB (200 frames with other light modes, 30 frames from Sweden), another network is slightly better.
- TGZ-Net is smaller than EMCAD-B2 but slower: 9.0 against 6.4 milliseconds per frame on an NVIDIA RTX 4070 SUPER.

## Code structure

```
TGZ-Net/
├── assets/                       architecture image of this page
├── splits/                       fixed file lists, no images
│   ├── protocol_A.json           training on Kvasir-SEG
│   ├── protocol_B.json           training on Kvasir-SEG and CVC-ClinicDB
│   └── external_polypdb.json     final test on PolypDB
├── src/tgznet/                   Python package of TGZ-Net
│   ├── models/
│   │   ├── dual.py               both branches and their fusion
│   │   ├── fovea.py              the guided zoom: warp and inverse warp
│   │   ├── plugin.py             training parts: style perturbation, signed-distance head
│   │   ├── selfzoom.py           scheme of SegMaR, built from our networks for comparison
│   │   ├── pvtv2.py              PVT-v2 encoder
│   │   ├── segverify.py          early design (its signed-distance target is still used)
│   │   └── emx_blocks.py         blocks tested during development, not part of TGZ-Net
│   ├── baselines/                builds every network from its run name
│   ├── data/                     dataset and augmentation
│   ├── engine/                   training and evaluation loop
│   ├── losses/                   structure loss
│   ├── metrics/                  segmentation metrics
│   └── utils/                    seeds, model size, small helpers
├── scripts/
│   ├── setup_third_party.sh      official baseline code and pretrained encoders
│   ├── data_audit.py             image sizes, polyp sizes, near-duplicates
│   ├── make_splits.py            builds the splits of Protocols A and B
│   ├── train.py                  trains and evaluates one network
│   ├── run_queue.sh              trains several networks in a row
│   └── exp/                      evaluation, experiments, statistics, tables, figures
├── requirements.txt
└── pyproject.toml
```

`data/`, `weights/`, `third_party/` and `runs/` are created locally and are not part of the repository.

## Installation

```bash
pip install -r requirements.txt
bash scripts/setup_third_party.sh
```

The second command downloads the official code of the baselines and the pretrained encoders. A CUDA graphics card is needed for training and
evaluation. The experiments were run with Python 3.12 and PyTorch 2.7.1.

## Data

Download the datasets from their owners and place them as follows:

```
data/raw/
├── Kvasir-SEG/        images/, masks/
├── PraNet/            TrainDataset/, TestDataset/ (the split published with PraNet)
├── PolypGen/          data_C1/ to data_C6/ (version 3, single frames)
└── PolypDB/           PolypDB.zip (only for the final test)
```

| | Training frames | Unseen sets |
|---|---|---|
| **Protocol A** | Kvasir-SEG, 720 (and 80 for validation) | CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, PolypGen Centers 1 to 6 |
| **Protocol B** | Kvasir-SEG and CVC-ClinicDB, 1450 | CVC-ColonDB, ETIS-LaribPolypDB, PolypGen Centers 1 to 6 |

The splits are already in `splits/`. They can be built again with `python -I scripts/make_splits.py data/raw splits`. All 60 frames of CVC-300 are
part of CVC-ColonDB, so CVC-300 is not counted as an unseen set.

## Training

```bash
# protocol, seed, one or more run names
bash scripts/run_queue.sh A 0 dual_cnxf_sw_sdf_sa_swa
```

This trains the dual network without the zoom. Results are written to `runs/<protocol>/<run name>/seed<seed>/`.

| Run name | Network |
|---|---|
| `dual_cnxf_sw_sdf_sa_swa` | dual network, used by TGZ-Net |
| `plug_emcad_b2_sw_sdf_sa_swa` | EMCAD-B2 with the full training strategy |
| `plug_emcad_b2_sa_swa`, `polyp_pvt_sa_swa` | baselines with our augmentation |
| `unet`, `unetpp`, `pranet`, `cfanet`, `meganet`, `segformer_b0`, `emcad_b0`, `emcad_b2`, `pvt_cascade`, `polyp_pvt` | published networks |

Parts of a run name: `sa` strong augmentation, `swa` weight averaging, `sw` style perturbation, `sdf` signed-distance head.

## Evaluation

```bash
RUN=runs/A/dual_cnxf_sw_sdf_sa_swa/seed0

# TGZ-Net: the trained dual network with the zoom switched on
FUSE=poe python scripts/exp/eval_all.py 384 --as dual_cnxf_fovd65e80m20p0_sw_sdf_sa_swa --tag extpoe $RUN

# the same network without the zoom
FUSE=poe python scripts/exp/eval_all.py 384 --tag poe $RUN

# a baseline
python scripts/exp/eval_all.py 384 runs/A/emcad_b2/seed0
```

`fovd65e80m20p0` describes the zoom: margin window 65, largest share of the axis 80%, largest magnification 2.0, not used in training.
`FUSE=poe` adds the logits of both branches.

### Experiments and statistics

All scripts are in `scripts/exp/`. Each one explains its options in its first lines.

| Script | Purpose |
|---|---|
| `fovea_zoom.py` | zoom settings on a trained dual network |
| `fovea_single.py` | guided zoom added to one trained network |
| `asym_scale.py` | whole frame enlarged for the convolutional branch |
| `extent_screen.py`, `fuse_screen.py` | zoom settings and fusion rules compared on Kvasir-SEG frames |
| `test_zoom_rules.py` | checks of the warp and its inverse |
| `bench384.py` | parameters, operations, latency |
| `best_check.py` | TGZ-Net against every baseline on every averaged metric |
| `cluster_test.py` | bootstrap over groups of similar frames, Wilcoxon test |
| `repeat_check.py` | effect of repeated frames |
| `without_cvc300.py` | lead and zoom gain without the 60 frames of CVC-300 |
| `false_marks.py` | marks on frames without a polyp |
| `ext_prepare.py`, `ext_eval.py`, `ext_results.py` | final test on PolypDB |

## Tables and figures

These scripts read the per-frame results in `runs/`, so the networks have to be trained and evaluated first.

| Script | Output |
|---|---|
| `make_tables.py` | draft tables in Markdown |
| `make_latex_tables.py` | LaTeX tables in `paper/ready/tables/` |
| `verify_tables.py` | independent check of every number in the LaTeX tables |
| `make_figures.py` | result figures in `docs/figures/` |
| `make_figures_column.py` | the same results as one-column figures |
| `make_qualitative.py` | example predictions. `ROWS=0,2,3` selects the rows, `OUT=name` the file name |

## Acknowledgments

This project builds on the official code of [PraNet](https://github.com/DengPingFan/PraNet), [Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT),
[CASCADE](https://github.com/SLDGroup/CASCADE), [EMCAD](https://github.com/SLDGroup/EMCAD), [MEGANet](https://github.com/DinhHieuHoang/MEGANet) and
[CFANet](https://github.com/taozh2017/CFANet). These are downloaded by the setup script. `src/tgznet/models/pvtv2.py` comes from
[PVT](https://github.com/whai362/PVT) (Apache License 2.0). We thank the owners of the datasets.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{hasan2026tgznet,
  title   = {{TGZ-Net}: Transformer-Guided Size-Adaptive Zoom in a Hybrid Transformer-{CNN} Network for Cross-Center Polyp Segmentation},
  author  = {Hasan, Meheraj and Hamim, Sultanul Arifeen and Che, Dunren and Mengistu, Tessema and Safran, Mejdl},
  journal = {IEEE Open Journal of the Computer Society},
  year    = {2026},
  note    = {under review}
}
```

Corresponding author: Mejdl Safran

## License

The code in this repository is released under the [Apache License 2.0](LICENSE).

The setup script downloads the code of other projects, which keep their own terms. The decoder of TGZ-Net comes from EMCAD, whose
[license](https://github.com/SLDGroup/EMCAD/blob/main/LICENSE) allows academic, research, experimental, and personal use but no commercial
use. The complete network is therefore limited to these purposes. The datasets and the pretrained weights also have their own terms.
