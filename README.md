# Image Change Detection using Gemma 4: Hurricane Ian building damage

Justin Rogers · M.S. Computational Science, George Mason University · Fall 2026

Coursework repository for **GGS 662 Agentic GeoAI** (the paper and agent in this repo), with the house, cloud and road
detection work from **GGS 680** in [`code/08_yolo_houses_roads_clouds_GGS680/`](code/08_yolo_houses_roads_clouds_GGS680/).

Can a vision language model (Gemma 4) learn to grade building damage from before and after satellite images, and how
does it compare with DINOv2 features and a linear classifier? Hurricane Ian, Fort Myers Beach, 1,077 labeled houses
in three areas, each area held out in turn. A Gemma co-scientist agent then tests hypotheses about the classifier's errors.

**This repository holds code, small result files, the paper, figures and slides. It holds no imagery, labels or model
weights.** Every dataset and model is linked in [Data sources](#data-sources-not-included) and [Models](#models-not-included).

---

## Start here

| I want to… | Go to |
|---|---|
| Read the paper | [`paper/JustinRogers_GGS662_ImageChangeDetection.docx`](paper/) |
| See the slides | [`presentation/Swipe_PAPER.pdf`](presentation/) |
| See the figures | [`figures/`](figures/) |
| Read the literature review (47 checked references) | [`literature/literature_review.md`](literature/literature_review.md) |
| See the agent's hypotheses and transcripts | [`code/03_agentic_coscientist/`](code/03_agentic_coscientist/) |
| Check a number in the paper | [`results/`](results/) and [`figures/fig_results_panel_numbers.csv`](figures/fig_results_panel_numbers.csv) |

## Headline results (held-out areas, four-class macro-F1)

| Model | Boone | LCSO | TFD | All three |
|---|---|---|---|---|
| DINOv2 ViT-L + linear classifier | 0.411 | 0.622 | 0.652 | 0.636 |
| DINOv2 ViT-g + linear classifier | 0.557 | 0.597 | 0.625 | 0.637 |
| Version C: Gemma 4 31B, LoRA on its vision encoder | 0.533 | 0.184 | 0.683 | 0.388 |
| Version B: DINOv2 → projector → Gemma 4 12B | 0.404 | 0.443 | 0.570 | 0.510 |
| Version A: Gemma 4 12B, raw pixels | – | – | 0.235 | – |

Untrained, every Gemma version scores near zero (0.047–0.065). Added layers (roads, clouds, SAR) gave no significant
gain. The agent tested six hypotheses; none improved the classifier significantly, and every number it quoted passed a
code check. The fourth area, **DIRT (439 houses), is sealed** as the final test and has not been read; no DIRT
output is in this repository.

---

## Repository map

```
GGS662_ImageChangeDetection/
├── paper/            final paper (.docx)
├── presentation/     slide deck (.pptx, .pdf) and the script that builds it
├── figures/          Figure 1 pipeline diagram, Figure 2 results panel, Figure 3 map panel (+ numbers CSV)
├── literature/       literature review with verified references
├── results/          small result files: per-model reports, Gemma class probabilities, cloud test, agent outputs
└── code/
    ├── 01_dinov2_damage_classifier/   DINOv2 features + linear classifier, fine-tuning, extra layers (SAR, clouds, roads, DPM)
    ├── 02_gemma_vlm_versions_ABC/     Gemma Versions A, B, C: data prep, training, scoring, paper figures
    ├── 03_agentic_coscientist/        Gemma 4 31B co-scientist: agent loop, tools, data APIs, hypotheses, transcripts
    ├── 04_dinov2_change_maps/         DINOv2 feature-change maps, binary damage, HOT xBD baseline
    ├── 05_cloud_segmentation_hrc/     DINOv2 cloud segmentation on HRC_WHU vs MSCFF (cloud IoU 0.922 vs 0.903)
    ├── 06_zero_shot_vlm/              first zero-shot Gemma test
    ├── 07_classical_image_processing/ Canny edges, Gabor texture, dark-channel de-hazing
    └── 08_yolo_houses_roads_clouds_GGS680/  YOLO26 house / cloud segmentation, OSM roads, GGS 680 final notebook
```

Each experiment folder has a `PLAN.md`. Every arm was written there **before** it ran, with its result appended after.
Read the PLAN first; it explains every script in the folder.

## Paper section → code

| Paper section | Code | Key files |
|---|---|---|
| Data: houses, labels, areas | `01_dinov2_damage_classifier` | `build.py` (crops, folds), `common.py` (classes, folds, seed 662) |
| Data: roads | `08_yolo_houses_roads_clouds_GGS680`, `01_…` | `osm_roads.py`; road distances in `build.py` |
| Methods: DINOv2 + linear classifier | `01_dinov2_damage_classifier` | `tokens.py` (features), `lp.py` (linear probe), `ft.py` (fine-tuning, LP-FT) |
| Methods: Version A (Gemma 12B, raw pixels) | `02_gemma_vlm_versions_ABC` | `make_data_A2.py`, `vlmA2.py`, `run_A.sh` |
| Methods: Version B (DINOv2 → projector → Gemma 12B) | `02_gemma_vlm_versions_ABC` | `make_data.py`, `vlmB.py`, `run_B2.sh`, `vlmB_zero.py` (untrained) |
| Methods: Version C (Gemma 31B, LoRA on vision encoder) | `02_gemma_vlm_versions_ABC` | `vlm31.py`, `run_31b.sh`, `run_31b_rest.sh` |
| Methods: feature layers (SAR, clouds, DPM) | `01_dinov2_damage_classifier` | `sar.py`, `get_cslc.py`, `cloud.py`, `dpm.py`, `coherence.py` |
| Methods: cloud model | `05_cloud_segmentation_hrc`, `08_…` | `hrc_dino.py`, `joint_test.py`; `train_yolo_hrc.py` |
| Methods: house detection (GGS 680) | `08_yolo_houses_roads_clouds_GGS680` | `train_yolo_house.py`, `house_yolo_dataset.py`, `GGS680_final_notebook.ipynb` |
| Methods: agentic co-scientist | `03_agentic_coscientist` | `agent.py` (loop), `tools.py` (DINO tools), `data_apis.py` (elevation, flood zone, OSM, SAR) |
| Results: scores, CIs, figures | `02_gemma_vlm_versions_ABC` | `vlm_score.py`, `report.py`, `vitg_compare.py`, `paper_figures.py` |
| Results: label-probability calibration (added for CSI/CSS 671, exploratory) | `02_gemma_vlm_versions_ABC` | `calibration.py` → `results/gemma_vlm/calibration.json` |
| Figure 1, redrawn pipeline diagram (added for CSI/CSS 671) | `02_gemma_vlm_versions_ABC` | `fig_pipeline.py` → `figures/fig_pipeline.png` |
| Results: agent | `03_agentic_coscientist` | `hypotheses.jsonl`, `transcripts/`, `PLAN.md` (H1–H6 results) |
| Final sealed test (not yet run) | `01_dinov2_damage_classifier` | `test_dirt.py` |

## Data sources (not included)

Download these yourself; the paths in the last column are where the code expects them (see [Running the code](#running-the-code)).

| Data | Used for | Link | License / access | Expected path |
|---|---|---|---|---|
| Maxar Open Data Program, Hurricane Ian (before 2022-01-21, after 2022-09-30, RGB 0.3 m) | all imagery | <https://www.maxar.com/open-data/hurricane-ian> · STAC: <https://maxar-opendata.s3.amazonaws.com/events/catalog.json> | CC BY-NC 4.0 | `data/Maxar/{before,after}/` |
| CRASAR-U-DROIDs building damage labels (Joint Damage Scale, satellite-aligned JSONs) | house footprints + labels | <https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs> · paper: <https://arxiv.org/abs/2407.17673> | see dataset card | `data/Maxar/labels/` |
| HRC_WHU cloud dataset | cloud model training / test | <https://github.com/dr-lizhiwei/HRC_WHU> | academic use | `data/HRC_WHU/` |
| OpenStreetMap roads (Overpass API, retrieved 2026-11-27) | road layer, road distances | <https://overpass-api.de> | ODbL 1.0 (<https://www.openstreetmap.org/copyright>) | `Fall2026/datasets/osm/` |
| Sentinel-1 RTC (gamma0, 10 m, VV+VH) | SAR layer | <https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc> | open, no login | `data/SAR/sentinel1_rtc/` |
| OPERA L2 CSLC-S1 bursts | SAR coherence | <https://search.asf.alaska.edu> | free NASA Earthdata login | `data/SAR/opera_cslc/` |
| NASA ARIA damage proxy map (Sentinel-1, track 48) | DPM layer | <https://aria-share.jpl.nasa.gov> | open | `data/SAR/aria_dpm/` |
| Microsoft Global ML Building Footprints | built share around each house | <https://github.com/microsoft/GlobalMLBuildingFootprints> | ODbL | `data/msbuildings/` |
| USGS 3DEP elevation (EPQS / downloader) | agent: elevation | <https://apps.nationalmap.gov/downloader/> · API <https://epqs.nationalmap.gov/v1/json> | public domain | `experiments/ian_agent/cache/` |
| FEMA National Flood Hazard Layer | agent: flood zone, base flood elevation | <https://hazards.fema.gov/femaportal/wps/portal/NFHLWMS> | public | fetched by `data_apis.py` |
| USGS STN Hurricane Ian high-water marks | agent: surge height | <https://stn.wim.usgs.gov/FEV/> (browser only; blocks scripts) | public domain | `experiments/ian_agent/cache/stn_hwm_ian.csv` |
| US Census geocoder | agent: area context | <https://geocoding.geo.census.gov> | public | fetched live |

## Models (not included)

| Model | Used in | Link |
|---|---|---|
| DINOv2 ViT-L/14 reg4 (`vit_large_patch14_reg4_dinov2.lvd142m`, timm) | classifier, Version B, cloud model | <https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m> |
| DINOv2 ViT-g/14 reg4 (`vit_giant_patch14_reg4_dinov2.lvd142m`, 1.13 B parameters) | classifier | <https://huggingface.co/timm/vit_giant_patch14_reg4_dinov2.lvd142m> |
| Gemma 4 12B, 4-bit (MLX) | Versions A and B | <https://huggingface.co/mlx-community/gemma-4-12B-it-qat-4bit> |
| Gemma 4 31B, 4-bit (MLX) | Version C | <https://huggingface.co/mlx-community/gemma-4-31b-it-4bit> |
| Gemma 4 31B via Ollama (`gemma4:31b`) | co-scientist agent | <https://ollama.com/library/gemma4> |
| HOT damage model (DINOv3-SAT + UperNet, xBD) | zero-shot baseline | <https://huggingface.co/hotosm/earthquake-damage-assessment-model> |
| Ultralytics YOLO26 (`yolo26x-seg.pt`) | house / cloud segmentation | <https://docs.ultralytics.com/models/yolo26/> |

Trained adapters and projectors (`*.safetensors`) are not included; re-create them with the run scripts.

## Running the code

- Hardware used: Apple Mac Studio (M-series, 64 GB unified memory), PyTorch on MPS, MLX for Gemma. Python 3.12.
- Main packages: `torch`, `timm`, `mlx`, `mlx_vlm`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `rasterio`, `pyproj`,
  `shapely`, `opencv-python`, `Pillow`, `matplotlib`, `h5py`, `ultralytics`, `onnxruntime`, `asf_search`, `requests`.
- **Paths are absolute** (`/Users/justin/School/...`). Change the `ROOT` / path constants at the top of each script, or
  recreate the same layout: `data/` (the sources above), `experiments/<folder>/` (code), `Fall2026/changeDetection/` (Gemma).
- Order: `01/build.py` → `01/tokens.py` → `01/lp.py` / `01/ft.py` → `02/make_data*.py` → `02/run_A.sh`, `run_B2.sh`,
  `run_31b.sh` → `02/vlm_score.py`, `report.py` → `02/paper_figures.py`. Agent: `ollama serve`, then
  `03/agent.py propose` → you approve → `03/agent.py run H<n>`.
- Long jobs were run under `caffeinate`. Seed 662 everywhere; bootstrap CIs use 2,000 resamples.
- `test_dirt.py` reads the sealed area. It is included for completeness; it is run once, only on the author's go.

## Not included, and why

- Imagery, labels, SAR and other data: licenses and size (tens of GB); linked above.
- Model weights and trained adapters: size; linked above or re-created by the scripts.
- Anything from the sealed DIRT area.
- Old drafts and backups (`*.bak*`), logs and caches.
- `school/scripts/` (`seal_data.py`, `build_final_nb.py`): tools for an earlier data layout whose paths no longer exist.

## Citing

Rogers, J. (2026). *Image change detection using Gemma 4: Code, results and paper* [Computer software]. GitHub.
<https://github.com/Jrog378/changeDetection>

## AI use

Claude Code (Anthropic) assisted with writing and debugging the code, checking the reported numbers and editing
drafts. Gemma 4 31B, run locally, is the research agent described in the paper. All results were reviewed by the author.
