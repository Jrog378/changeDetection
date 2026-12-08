# Original DINO change detection, rebuilt on the Ian data (plan, 2026-11-29)

Status: **PLAN, fixed before any run.** Same crops, outlines and areas as `../ian_dino_layers` (data read from there).
**DIRT stays sealed**: no map is made and no building is scored there. Boone, LCSO and TFD are development only.

## Part A: the GGS 662 binary building model (as in GGS662-FinalProject `PIPELINE.md`)
- Task: damaged (major damage or destroyed) vs intact (no damage). Minor, un-classified and obscured are left out,
  as in the original. Development buildings: 603 intact, 122 damaged (Boone 234/7, LCSO 237/72, TFD 132/43).
- Input / model: unchanged from the original and from `ian_dino_layers`: grey 224 px crops at 0.5 m, before matched
  to after, DINOv2 ViT-L/14 reg4, tokens averaged inside the outline -> [before, after, after - before] -> linear head.
- Split (original): **5-fold cross-validation by 225 m block** (blocks = floor(x / 225 m), floor(y / 225 m) in the
  image CRS, pooled over the three areas; `GroupKFold`, so each fold gets whole blocks).
- Arms:
  - `bin_lp`: frozen tokens (`tokens.npy`), standardised, logistic regression (no class weights, as the original);
    C from {1e-4 ... 1e-1} picked by inner 4-fold block CV on the training folds (accuracy).
  - `bin_ft`: LP-FT, `ft.py` settings (Addendum 2 of `ian_dino_layers/PLAN.md`) with the original's differences:
    2-class cross-entropy without class weights, drop path 0.1. Fixed 10 epochs (the original kept the best epoch
    on validation; there is no separate validation set here, so the epoch count is fixed instead).
- Measures: accuracy (primary, as the original), recall, precision and F1 of "damaged", ROC AUC; 95% CI by block
  bootstrap (2000). Also per area. Compared with the original 0.944 only as context (different buildings / areas).

## Part B: patch-feature change maps (as in GeoAI-Descriptions `change.py`)
- Map: each before/after image pair -> patch features (last layer, CLS and registers dropped, L2-normalised) -> for
  each after patch the best cosine match among before patches within **3 patches** -> change = 1 - best match.
  Patches with no data on either date = 0. No training.
- Area windows: the extent of each development area's buildings + 112 m, read at 0.5 m from the Maxar scenes. Tiled:
  672 px windows, the central 448 px kept (112 px margin so the 3-patch search never runs off a tile).
- Backbones (4 maps):
  1. `v2` frozen DINOv2 ViT-L/14 reg4, grey matched input (our recipe).
  2. `v2ft` the fine-tuned DINOv2 from the 4-class baseline `ft` config, **leave-one-area-out**: the map of an area
     uses the model trained on the other two areas (rerun as `ft_save` in `ian_dino_layers`, weights saved).
  3. `v3` frozen DINOv3 ViT-L/16 SAT-493M (`timm/vit_large_patch16_dinov3.sat493m`, DINOv3 License; user OK'd the
     download), the same grey matched input.
  4. `v3rgb` DINOv3 SAT on RGB with its satellite normalisation: the original GeoAI-Descriptions recipe.
- Building score: mean change over the building's outline pixels.
- Measures (threshold-free; there is no no-change control pair on disk, so no threshold is set): ROC AUC damaged
  (major + destroyed) vs intact, AUC any damage (minor + major + destroyed) vs intact, Spearman with the 4-level
  label; per area and pooled; block-bootstrap 95% CIs; paired bootstrap of AUC differences between maps.
- Figures: before / after / change map per area, building outlines coloured by label.

## Order (one GPU job at a time)
1. `bin_lp` (CPU, minutes). 2. `bin_ft` (~30 min). 3. `ft_save` (~25 min; saves 3 fold models, ~1.2 GB each,
in `ian_dino_layers/out/ft_save/`). 4. Change maps (minutes per backbone). Then report; DIRT only on the user's go.

## Addendum 1 (2026-11-29 21:30, before any DINOv3 run): DINOv3 replication
- Part A on DINOv3 SAT (`BACKBONE=v3`, see `ian_dino_layers/PLAN.md` Addendum 5): `bin_lp_v3`, `bin_ft_v3`, same
  blocks, folds and settings; compared with `bin_lp` / `bin_ft` on the same buildings (paired block bootstrap).
- Part B: a fifth map `v3ft` from the leave-one-area-out fine-tuned DINOv3 (`ft_v3` weights), scored with the others.

## Addendum 2 (2026-11-29 23:40, before HOT is run): comparison with the HOT OSM damage model
- Model: `hotosm/earthquake-damage-assessment-model` (Hugging Face; frozen DINOv3-SAT ViT-L/16 + UperNet decoder,
  trained on xBD train + tier3, which includes hurricanes; Joint Damage Scale classes = CRASAR's; CC BY-NC-SA 4.0),
  `model.onnx` in `/Users/justin/School/models/hotosm/`, run with onnxruntime on CPU (`hot.py`).
- Preprocessing exactly as GeoAI-Descriptions `hot_damage.py` (pre_post mode): 0.55 m RGB, global co-registration
  shift, 2-98 percentile stretch, ImageNet normalisation, 512 / 384 Gaussian-blended windows, T = 1.1719, 80th
  percentile of expected severity per footprint -> class; p_damage = P(major) + P(destroyed), 80th percentile.
- Same development buildings only (Boone, LCSO, TFD); DIRT is not read. HOT is not trained on Ian, ours are
  (leave-one-area-out / block CV), so HOT is a zero-shot transfer baseline; reported as such.
- 4-class: macro-F1 of HOT vs lp, lp_LB, ft, ft_S4_noXC, lp_v3, lp_LB_v3 (block-bootstrap 95% CI of the difference).
- Binary (damaged vs intact, 725 buildings): accuracy, AUC; vs bin_lp, bin_ft, bin_lp_v3, bin_ft_v3 with exact
  McNemar and block-bootstrap CIs of the accuracy and AUC differences.

## Correction (2026-11-30 17:15): binary AUC, pooled vs per fold
Pooled out-of-fold AUC understates the cross-validated models (fold-specific intercepts; see ian_dino_layers PLAN
Addendum 7). HOT is zero-shot, so it has no such penalty. Per-fold mean AUC (same 5 block folds): HOT 0.989;
bin_ft 0.984; bin_ft_v3 0.981; bin_lp_v3 0.973; bin_lp 0.972 (pooled: 0.968 / 0.966 / 0.971 / 0.943). HOT still
ranks damaged vs intact better, but by 0.005-0.017, not 0.02-0.04. Accuracy comparisons (threshold 0.5 within each
fold) are unaffected.

## Addendum 3 (2026-11-30 20:20, before running): HOT with an Ian cut-off chosen on training data only
HOT's own decision rule over-calls damage on Ian (recall 0.97, precision 0.59). Fair re-test, nothing tuned on the
held-out data:
- Binary: for each of the 5 block folds, the HOT p_damage threshold that maximises accuracy on the other 4 folds is
  applied to the held-out fold (grid: every unique value). Compared with our binary models by accuracy, block
  bootstrap 95% CI and exact McNemar.
- 4-class: for each held-out area (leave-one-area-out over Boone / LCSO / TFD), three ordered cut-offs on HOT's
  severity score maximising 4-class macro-F1 on the other two areas (grid search over severity quantiles), applied to
  the held-out area. Compared with lp_LB / ft_S4_noXC by paired bootstrap of macro-F1.
