# DINOv2 + extra information layers for Hurricane Ian building damage (plan, 2026-11-29)

Status: **PLAN, nothing built or run.** Decisions taken with the user on 2026-11-29 are recorded below. Arms are
fixed here before they train. The test area stays sealed until one pre-declared read, on the user's go.
The cloud-segmentation DINOv2 gets its own extra-layer arms: `experiments/hrc_dinov2/PLAN.md`, Addenda 4 and 5.

## Question
Does giving DINOv2 more than RGB (cloud masks, building masks, SAR change, a SAR damage-proxy map, roads, classical
image features) improve building damage classification, and where in the network should each kind of information go?

## Base task (the "original training", rebuilt here)
- Model: DINOv2 ViT-L/14 reg4 (`vit_large_patch14_reg4_dinov2.lvd142m`, 304 M weights, 24 blocks, width 1024).
- Input per building: Maxar **before** (2022-01-21, 10400100703E5500) and **after** (2022-09-30, 10300100DB06A700)
  crops centred on the building, 224 px at 0.5 m (112 m), grey, histogram-matched before -> after (GGS 662 recipe).
- Building vector: DINOv2 patch tokens averaged inside the building outline, for each date ->
  [before, after, after - before] (3 x 1024) -> classifier head.
- Two baselines, both RGB only: **LP** (frozen backbone, linear head) and **FT** (LP-FT: head first, then the whole
  model at a low rate with layer decay, like `lpft_lowlr` on clouds).

## Labels and target (decided: evaluate minor and major separately)
- CRASAR-U-DROIDs after labels, **4 classes**: no damage, minor, major, destroyed. The head is trained on the 4
  classes (cross-entropy).
- Dropped: un-classified, obscured, and the 20 LCSO/TFD duplicates whose two damage labels disagree (the other 80
  duplicates kept once).
- Counts per area (before dropping; duplicates included):

  | Area | no damage | minor | major | destroyed |
  |---|---|---|---|---|
  | Boone | 234 | 45 | 3 | 4 |
  | DIRT | 198 | 148 | 23 | 67 |
  | LCSO | 237 | 200 | 17 | 55 |
  | TFD | 172 | 149 | 20 | 40 |

- Reported for every arm: per-class recall/precision/F1 and the 4-class confusion matrix; **primary measure = 4-class
  macro-F1**. Also reported, from the same predictions: 3 classes (major + destroyed merged), any damage vs none, and
  major-or-destroyed vs the rest. If "major" proves too small to learn (63 in all), the merged 3-class result becomes
  the headline - decided in advance here, so it is not a post-hoc choice.

## Splits (decided: by area, so no data is lost to block gaps)
- **Sealed test area: DIRT** (436 labelled buildings; 148 minor, 23 major, 67 destroyed). It is >= 1.2 km from every
  other area, so no test building neighbours a training building.
- **Development: leave-one-area-out over Boone, LCSO, TFD** (3 folds); out-of-fold predictions pooled over the three
  areas for the CV scores (Boone alone has only 7 major/destroyed). LCSO and TFD share a border: each duplicated
  building is assigned once; buildings near that border are spatial neighbours across folds (accepted for
  development only; the test area has no such neighbours).
- Note: DIRT was the validation area of the house YOLO model (used to stop its training), so YOLO building masks on
  DIRT (layer B2) are slightly optimistic. B1 (true outlines) is the primary building layer anyway.

## Information layers (decided: true data first, model predictions only where no true data exists)
| id | Layer | Source | Kind | Resolution | Status |
|---|---|---|---|---|---|
| B1 | Building mask | label outlines (CRASAR + Microsoft fill) | true data | image | ready |
| B2 | Building mask | house YOLO predictions | model | image | fallback / realism check |
| R | Roads | OSM layer (`Fall2026/datasets/osm`) | true data (today's network) | vector | ready |
| C | Cloud mask, before + after | DINOv2 cloud model `lpft` on the Maxar crops (no cloud labels exist for Maxar) | model | image | to build; check by eye |
| F | Classical feature maps | the 12 maps of `hrc_dinov2/PLAN.md` Addendum 4 | computed | image | to build |
| S | SAR change | Sentinel-1 RTC path 48, 2022-09-20 -> 10-02 (VV, VH log-ratio); 01-23 as a no-storm reference | true data | 10 m | **later** (user gets Earthdata login) |
| D | Damage proxy map | NASA ARIA DPM for Ian, if it covers Fort Myers Beach | derived product | ~30 m | **later**, with S |
| H | De-haze (pre-processing) | He 2011 inside the cloud masks | computed | image | one arm |

## Where information can enter the network
| id | Insertion point | How | Fits layers |
|---|---|---|---|
| E | **Early: patch embedding** | Conv 3 -> 3+k channels; new weights start at 0 (step 0 = RGB model); own lr 1e-4 outside layer decay. Needs fine-tuning. | B, C, F, S/D upsampled |
| T | **Extra token** | Per-building numbers -> small MLP -> one extra token next to CLS and the 4 registers. | S, D, R, C/B summaries |
| P | **Pooling** | Weight the token average by masks (cloud-free tokens count more; building mask instead of the outline). | C, B |
| L | **Late: head** | Per-building numbers (cloud share, SAR change mean/std, DPM, road distance, neighbour damage context) concatenated to [before, after, diff]. Works with a frozen backbone. | S, D, R, C, B summaries |
| X | **Auxiliary target** | Second head predicts a layer (cloud share, SAR change) during training only. | C, S |

## Stages
0. **Build + checks**: crops, labels, area folds; cloud masks on Maxar (look at them); B1/B2 masks; road distances;
   classical maps. Coverage and missing data reported per layer. S and D are added when the SAR is available;
   every stage below is re-run for them then (no other arm changes).
1. **Baselines**: LP and FT, leave-one-area-out CV.
2. **Screening, frozen backbone, all combinations** (minutes each; tokens extracted once): every subset of the
   available per-building layers at **L** (now {B, C, R} = 7 arms; with S and D, 31), plus P vs plain pooling for
   C and B. Exploratory: ranked by CV macro-F1, no significance claims.
3. **Insertion point, fine-tuned** (~1-2 h each with 3 folds): for layers that helped in stage 2 or are image-level
   by nature (B, C, F), compare E vs T vs L one layer at a time; plus H (de-haze) and X (auxiliary cloud target).
4. **Combined model**: every helpful layer at its best point, then **leave-one-out** ablations.
5. **Single test read on DIRT** (only with the user's go): baselines LP + FT, the best screening model, the combined
   model and its leave-one-outs. Nothing else is tested.

## Measures and statistics
- Same buildings and folds for every arm. Paired comparisons with the baseline: bootstrap 95% CI of the macro-F1
  difference (resampling buildings), McNemar on correct/incorrect; Holm correction across the stage-5 comparisons.
  Stages 2-3 are exploratory.
- Subsets reported separately: cloud-affected buildings (~73 in the Ian areas), and (later) buildings with/without a
  usable SAR value.

## Budget (rough)
Stage 0 ~half a day. Stage 1 ~2 h. Stage 2 < 1 h. Stage 3 ~10-15 h (overnight). Stage 4 ~8-12 h. GPU runs one at a
time, own process, `caffeinate`, never resumed.

## Addendum 1 (2026-11-29, before any build or training): decisions at the start of Stage 0
- **All label classes kept** (user: "keep all the classes and reevaluate after"). Nothing is dropped: no damage, minor,
  major, destroyed, **un-classified** (10) and **obscured** (1) are all training targets (6-class head). The 100
  LCSO/TFD duplicates are kept **once** (the LCSO copy, same rule as `Fall2026/house_dataset.py`), the 20 whose two
  labels disagree included, with the other copy's label stored (`label_other`) so they can be checked later.
  Reported for every arm: 6-class macro-F1 (all classes) **and** the 4-class macro-F1 over buildings whose label is one
  of the 4 damage classes (still the primary measure), plus the merged 3-class and binary views. Whether to drop
  un-classified/obscured is re-decided after Stage 1, from the CV results only.
- **Crops**: Maxar after and before resampled (bilinear) to 0.5 m; a 448 px (224 m) RGB context window per building
  centre is stored for both dates; the model crop is its central 224 px (112 m). Grey + before->after histogram
  matching are done at feature time (GGS 662 recipe).
- **C (cloud)**: `experiments/hrc_dinov2/out/lpft/best.pt` run on the 448 px context window (its training tile size),
  probability kept for the central crop; checked by eye on a montage before use.
- **B2 (YOLO buildings)**: not made for **Boone** (house-detection sealed test area) until the user does that test
  read. On LCSO/TFD the YOLO model saw these tiles in training (in-sample) and DIRT was its validation area, so B2 is a
  realism check only; B1 (true outlines: CRASAR + Microsoft fill) is the building layer used in the main arms.
- **R (roads)**: distance from the building outline to the nearest OSM drivable road (main/residential/service) and to
  the nearest main road (`Fall2026/datasets/osm/osm_roads_ian.geojson`).
- **F (classical)**: the 12 maps of `hrc_dinov2/PLAN.md` Addendum 4, computed on the 448 px context window (so CLAHE
  and equalisation see more than the crop), blue channel as in `final.ipynb`.
- Stage 1 LP: frozen tokens extracted once (all areas; DIRT tokens are stored but DIRT is never scored before the
  test read), multinomial logistic regression with balanced class weights, leave-one-area-out over Boone/LCSO/TFD.

## Addendum 2 (2026-11-29, Stage 1 LP done, Stage 2 screening in progress)
- LP baseline (frozen, leave-one-area-out over Boone/LCSO/TFD, C picked by inner area CV): 4-class macro-F1 0.612.
- First L screening run: the 2-8 summary columns sat next to 3072 standardised token columns under one L2 penalty
  (picked C ~ 1e-4), so the head ignored them (all 7 subsets within +-0.003 of the baseline). That is a test-design
  flaw, not evidence about the layers. **Fix (applies to all L arms from here on):** after standardising, the k
  summary columns are multiplied by sqrt(3072 / k), so the summary group and the token group carry the same total
  variance (equal prior weight per group) under the shared penalty. The first run is kept as `lp_L*_noscale`.
- P (pooling) arms are unaffected: PC (cloud-free patches weigh more) 0.618; PB (neighbouring buildings mixed into
  the pooling) 0.496, clearly worse - the building's own outline is the right pooling region.
- L arms with the scaling fix: B 0.636 (best; building size + built-up share), C 0.607, R 0.613, BC 0.611, BR 0.615,
  CR 0.612, BCR 0.609. Only B moves the score; exploratory, no significance claim.
- Cloud layer check by eye (`data/cloud_montage_*.png`): the before image (2022-01-21) has real cloud and the masks
  follow it well (63 buildings > 5% covered); the after image is clear and its few detections are false (bright sand /
  debris blobs, 2 buildings > 5%). So C carries information for the before date only.
- B2 (YOLO) on LCSO/TFD/DIRT: 82.5% of labelled buildings found at IoU >= 0.5 (median IoU 0.78).

**Fine-tuned arms (`ft.py`), fixed before the first run:** LP-FT. Stage 1: head only on frozen pooled features
(AdamW lr 1e-3, wd 0.1, 100 epochs, standardisation folded into the head). Stage 2: whole model 10 epochs, batch 8
buildings, AdamW, backbone lr 1e-5 with layer decay 0.75, head lr 1e-4, wd 0.05, 50-step warm-up + cosine, bf16,
grad clip 1, flips/rot90 shared by both dates and the masks. Class-weighted cross-entropy (balanced, capped at 20:
"obscured" has one building). Fixed epoch count, no early stopping (no inner validation set), seed 662.
E: extra maps through a zero-initialised 14x14 conv added to the patch embedding, lr 1e-4 outside the layer decay.
Queue: `ft` (baseline), `ft_EB` (B1 all-buildings mask), `ft_EC` (cloud probability of that date), `ft_EF` (12 classical
maps). T (extra token) and X (auxiliary target) arms follow after these.

## Addendum 3 (2026-11-29 evening, Stage 3 E arms done; T, L-fine-tuned and X arms fixed before running)
- E arms (4-class macro-F1, leave-one-area-out): ft 0.609, ft_EB 0.628, ft_EC 0.610, ft_EF 0.597. Frozen lp_LB 0.636
  is still the top score. ft_EB has the best major (0.273) and destroyed (0.933) F1; ft_EF the best 3-class (0.719)
  and major/destroyed (0.825). Exploratory, no significance claims (Boone has 7 major/destroyed buildings).
- Next queue (`run_queue_tx.sh`), everything else exactly as the E arms (LP-FT config in Addendum 2):
  - `ft_TB`, `ft_TC` (**T**): per-image numbers standardised on the training areas -> MLP k -> 256 -> 1024 (GELU,
    last layer zero-init) + a learned base token (starts as the mean of the 4 register tokens) -> one extra token
    after CLS + registers; trains at lr 1e-4 outside layer decay. B: log area, built-up share (both dates); C: cloud
    share of the building and of the crop, that date. Not an exact no-op at step 0 (the extra token joins attention);
    the LP stage fits the head on the features with the token in place.
  - `ft_LB`, `ft_LC` (**L**, fine-tuned): the lp.py summaries (B 2, C 4 columns), standardised on the training areas,
    concatenated before the head; group-scaled x sqrt(3072 / k) in the LP stage as in lp.py.
  - `ft_XC` (**X**): linear head on every patch token predicts that patch's cloud share, before date only (after-date
    detections are false, Addendum 2); BCE weight 1.0 added to the loss; training only, not used for predictions.
- H (de-haze) stays deferred (`deferred-dehaze-retest`). Stage 4 is chosen after this queue from E/T/L results.

## Addendum 4 (2026-11-29 20:10, Stage 3 done; Stage 4 fixed before running)
- Stage 3 (4-class macro-F1; paired bootstrap 95% CI of the difference vs `ft`, 2000 resamples of the 1077 dev
  damage-labelled buildings): ft 0.609; EB 0.628 [-0.015, +0.054]; EC 0.610; EF 0.597; TB 0.610; TC 0.628
  [-0.019, +0.059]; LB 0.619; LC 0.628 [+0.000, +0.042]; XC 0.629 [-0.005, +0.048]. Frozen: lp 0.612, lp_LB 0.636
  (lp_LB - lp +0.024 [-0.014, +0.062]). Nearly all of the movement is major-damage F1 (34 major buildings in dev).
  Exploratory; no arm is clearly better.
- Best point per layer: B -> E (0.628 vs L 0.619, T 0.610); C -> T, L and X tie (0.628-0.629); L is taken for
  the C input (simplest, narrowest CI) and X is kept as well because it is a training target, not an input. F, H are
  dropped.
- Stage 4 queue (`run_queue_s4.sh`), same LP-FT config: `ft_S4` = E:B + L:C + X:C; leave-one-out `ft_S4_noEB`
  (L:C + X:C), `ft_S4_noLC` (E:B + X:C), `ft_S4_noXC` (E:B + L:C). Then the final pick; DIRT only on the user's go.

## Addendum 5 (2026-11-29 21:30, before any DINOv3 run): the best DINOv2 versions replicated on DINOv3
- User request: rerun the best DINOv2 versions with DINOv3 ViT-L/16 SAT-493M (`timm/vit_large_patch16_dinov3.sat493m`,
  DINOv3 License). Switch: `BACKBONE=v3` (common.py); everything else unchanged: the same 224 px grey crops at 0.5 m
  (before matched to after), now 14 x 14 patches of 16 px; DINOv3-SAT mean / std; outputs get the `_v3` suffix.
- Arms (same folds, seeds and settings as their DINOv2 twins): `lp_v3` (LP baseline), `lp_LB_v3` (best frozen),
  `ft_v3` (FT baseline, weights saved for the change map), `ft_v3_LCXC` = L:C + X:C (`ft_S4_noEB`, best fine-tuned
  so far, 0.632). T and E arms are not replicated (T is built for the DINOv2 ViT class; E:B did not survive Stage 4).
- Comparison: each DINOv3 arm against its DINOv2 twin, paired bootstrap of the 4-class macro-F1 difference.
- Added after `ft_S4_noXC` finished (0.636, written after Addendum 5 above, before any DINOv3 run): `ft_v3_EBLC` =
  E:B + L:C (the `ft_S4_noXC` twin) is replicated too, after the rest of the DINOv3 queue (`run_queue_v3b.sh`).

## Addendum 6 (2026-11-30 14:40, before any SAR arm runs): layer S, Sentinel-1 backscatter change
- Data (no Earthdata login needed after all): Sentinel-1A RTC gamma0 (10 m, VV + VH, EPSG:32617) from Microsoft
  Planetary Computer `sentinel-1-rtc`, clipped to the Maxar extent: `data/SAR/sentinel1_rtc/` (`manifest.json`).
  Departures from the original S row: before = mean of the track's pre-storm dates (less speckle) instead of the
  single 09-20 date; both tracks used (48: 08-15/08-27/09-20 -> 10-02; 121: 08-20/09-01/09-13/09-25 -> 10-07); no
  01-23 no-storm reference (the download covers Aug-Oct only); no damage-proxy map (D) yet.
- Per-building values (`sar.py` -> `data/sar.csv`, outline + 10 m buffer, all touched pixels, dB of mean power):
  sar_dvv_48, sar_dvh_48, sar_dvv_121, sar_dvh_121 (after - before), sar_vv_pre, sar_vh_pre. Computed for every
  building; DIRT is never scored. Class medians were printed once on the development areas when the file was built
  (descriptive only; nothing was fitted).
- Arms (frozen DINOv2 LP, same folds / seed / C grid / group scaling as lp.py):
  `lp_LBS` = lp_LB + S (primary), `lp_LS` = lp + S, `lp_Sonly` = the 6 SAR values alone (no DINO tokens; same
  inner-CV C choice).
  Binary GGS 662 task (`ian_change/binary.py`, same 225 m block folds): `bin_sar` (SAR alone) and `bin_lpS`
  (frozen DINOv2 + S at the head, group scaled).
- Comparisons (paired bootstrap 95% CI of the difference, 2,000 resamples of buildings, seed 662):
  lp_LBS - lp_LB on 4-class macro-F1 (primary) and major F1; lp_LS - lp. Binary: bin_lpS - bin_lp and bin_sar -
  bin_lp on accuracy and AUC (block bootstrap). A difference counts only if its CI excludes 0.
- Expectation stated before running: S may help major vs destroyed (VV rise vs VH drop), but 10 m pixels are larger
  than most buildings, so a small or null effect is likely. No fine-tuned SAR arm unless a frozen arm helps.
- **Results (2026-11-30 15:10):** S hurts. lp_LBS 0.586 vs lp_LB 0.636 (-0.050 [-0.094, -0.006]); lp_LS 0.573 vs lp
  0.612 (-0.040 [-0.076, -0.005]); major F1 -0.095 / -0.094 (CIs include 0). lp_Sonly 0.254 (near chance). Binary:
  bin_lpS accuracy 0.950 / AUC 0.936 vs bin_lp 0.956 / 0.943 (accuracy -0.011 to -0.001); bin_sar accuracy 0.832
  (predicts no damaged building), AUC 0.421. No fine-tuned S arm (rule above).
- POST HOC, descriptive only: per-area univariate AUC (damaged vs intact) shows the SAR change carries damage signal
  inside each area but **its direction flips between areas**: sar_dvh_48 AUC 0.96 in Boone vs 0.33 (LCSO) and 0.29
  (TFD), i.e. VH rises at damaged buildings in Boone and falls in LCSO / TFD; sar_dvh_121 0.81 vs 0.41 / 0.41. A model
  trained on two areas therefore learns the wrong sign for the third. Not tested further; candidate explanations
  (standing water vs debris, look geometry, label source) are open.
- CORRECTION (2026-11-30 15:50, post hoc, descriptive): the "sign flip" above rests on Boone's 7 damaged buildings
  (3 major, 4 destroyed), which were unusually dark before the storm (VH about -16 dB vs -13.5 dB elsewhere, on every
  pre-storm date) and brightened after. In LCSO + TFD (127 of the 134 damaged development buildings) the signal is
  consistent: destroyed buildings lose VH (about -13.5 dB before -> -14.5 / -14.9 dB on 10-02 / 10-19, so it persists
  and is not standing water). It is weak at building level: median |VH change| between two pre-storm dates 0.83 dB
  (noise) vs 1.02 dB for intact and 1.65 dB for destroyed buildings across the storm; the pre-pre change has AUC 0.46
  (no signal, as it should). Subtracting the local (150 m) background change does not help (AUC 0.643 -> 0.582
  inverted). Series saved in `data/sar_series.npy`.
- POST HOC exploration (2026-11-30 16:00, `sar_explore.py`, `out/sar/`): stacking all 7 pre-storm and 3 post-storm
  dates halves the noise floor (median |VH change| between pre-date halves 0.83 -> 0.48 dB). Single-variable AUCs
  (stacked VH change, lower = damaged): damaged vs intact 0.68 (LCSO+TFD 0.70); destroyed vs rest 0.74 (0.75);
  major vs minor 0.54 (0.58), no better than the pre-pre noise variable (0.59), i.e. no major/minor information.
  Boone's 7 damaged buildings: 2 have no before image (#8, #53: outside the before scene), 3 have a clouded before
  image (#135, #171, #281), and several are commercial lots that were dark (open ground) in SAR before; they are
  atypical, not a different physical response. Map: a backscatter-loss line runs along the Gulf shoreline of the
  island; large brightening on the mainland marsh / mangrove north of the bay (vegetation or wetness, not buildings).

## Addendum 7 (2026-11-30 16:40, before any of these arms runs): SAR, cleaner version (route A)
Motivation (post hoc, so these arms are exploratory, not confirmatory): stacking dates halves the SAR noise; the 6
single-date S values with group scaling hurt (lp_LBS), while one SAR value alone (agent H5) moved major F1 +0.043
(inconclusive). Hypothesis: the S-layer loss came from noise and over-weighting, not from SAR as such.
- S2 = stacked change from `out/sar/stacked.csv`: dvh, dvv (7 pre-storm dates -> 3 post-storm dates, both tracks).
- SG = S2 gated by optical availability: g = 1 if the before image is missing or clouded on the building
  (valid_before < 0.5 or cloud_bldg_before > 0.5), else 0; columns dvh*g, dvv*g, g. SAR then only speaks where the
  optical before image cannot.
- Arms (frozen DINOv2 LP, lp.py, same folds / seed / C grid): `lp_LBS2` (group scaled, as every L arm),
  `lp_LBS2_noscale` (summaries plain-standardised, no group scaling), `lp_LBSG` (group scaled). Binary
  (`ian_change/binary.py`): `bin_lpS2`, `bin_sar2` (S2 alone).
- Comparisons: each vs lp_LB (bin_lp), paired bootstrap 95% CI (2,000, seed 662) of 4-class macro-F1 and major F1;
  binary: accuracy and AUC, block bootstrap. Counts as a gain only if the CI excludes 0. With 5 arms and no
  correction, a single CI excluding 0 is treated as a lead for a later pre-declared test (DIRT), not a finding.
- **Addendum 7 results (2026-11-30 17:10):** no gain, but no longer significantly worse. vs lp_LB (0.636):
  lp_LBS2 0.617 (-0.019 [-0.050, +0.013]), lp_LBS2_noscale 0.612 (-0.024 [-0.060, +0.015]), lp_LBSG 0.614 (-0.022
  [-0.056, +0.010]); major F1 -0.04 to -0.05, CIs about +-0.11. Binary bin_lpS2 = bin_lp (per-fold AUC 0.968 vs
  0.972). Conclusion: cleaner SAR removes the harm of the 6-value S layer but adds nothing to frozen DINOv2.
- **Scoring artefact found (applies to every cross-validated binary AUC reported so far):** pooling out-of-fold
  probabilities across the 5 block folds mixes fold-specific intercepts; with strong regularisation (C chosen by
  accuracy) predictions collapse toward each fold's base rate and the pooled AUC is biased down. bin_sar / bin_sar2
  pooled AUC 0.42 vs per-fold mean 0.62 / 0.66 (the SAR-only model ranks correctly inside every fold with enough
  damaged buildings). From now on binary AUC is reported as the per-fold mean (pooled shown alongside).

## Addendum 8 (2026-11-30 17:25, before any D arm runs): layer D, NASA ARIA damage proxy map (route B)
- Data: ARIA DPM2 (multi-temporal coherence-based), Sentinel-1 track 48, 2022-04-05 to 2022-10-02, ~30 m, EPSG:4326
  RGBA colour GeoTIFF (`data/SAR/aria_dpm/ARIA_DPM_Sentinel-1_T048.tif`, aria-share.jpl.nasa.gov). Credit:
  "Contains modified Copernicus Sentinel data (2022), processed by ESA and analyzed by the NASA-JPL/Caltech ARIA team".
- Decoding: transparent = 0 (no flagged change); otherwise intensity = (1 + (255 - G) + (255 - R)) / 383 along the
  yellow (255,255,0) -> red (255,0,0) -> dark red (128,0,0) ramp (0-1, higher = larger coherence loss).
- Per building (`dpm.py` -> `data/dpm.csv`): outline + 15 m buffer reprojected to EPSG:4326, all touched pixels:
  dpm_mean, dpm_max, dpm_frac (share of flagged pixels). DIRT computed, never scored.
- Arms: `lp_LBD` (lp_LB + D, group scaled; primary), binary `bin_dpm` (D alone) and `bin_lpD`. Comparisons as in
  Addendum 7 (paired bootstrap vs lp_LB / bin_lp; binary AUC as the per-fold mean). Descriptive single-variable AUCs
  (damaged vs intact, destroyed vs rest, major vs minor) are reported for dpm_mean next to the stacked VH change.
- Expectation: coherence responds to any structural change, so D may separate major from minor better than
  amplitude did; at 30 m (about one pixel per building) a small effect is still the most likely outcome.
- **Addendum 8 results (2026-11-30 17:45):** descriptive single-variable AUC of dpm_mean: damaged vs intact 0.82,
  destroyed vs rest 0.80, major vs minor 0.68 (amplitude 0.68 / 0.74 / 0.54); mean DPM rises with class (0.19 / 0.28 /
  0.44 / 0.55). Arms: lp_LBD 0.628 vs lp_LB 0.636 (-0.008 [-0.034, +0.018]; major F1 +0.000 [-0.091, +0.091]);
  bin_dpm (DPM alone) per-fold AUC 0.802 (pooled 0.770); bin_lpD 0.971 vs bin_lp 0.972 (diff CI [-0.014, +0.011]).
  POST HOC: DPM correlates only moderately with the DINOv2 expected severity (Spearman 0.34), but on true major vs
  minor DINOv2 P(major) ranks better (0.77 vs 0.68), and among buildings DINOv2 calls none/minor DPM separates the
  23 hidden majors from minors only weakly (0.61). Conclusion: free 10-30 m SAR carries real, partly independent
  damage information (coherence > amplitude), but with 0.5 m optical available it adds nothing measurable to a
  frozen DINOv2 model at this sample size (34 major buildings).

## Addendum 9 (2026-11-30 18:10, before any run): SAR as full pixel layers at insertion point E (user request)
User: "add SAR to the imagery, use it as an additional layer, like RGB ... interpolate up, do not change the RGB".
- Channels (`sar_channels.py` -> `data/sar_{before,after}.npy`, float16 [N, 2, 224, 224]): Sentinel-1 RTC VV and VH
  in dB, bilinearly interpolated from 10 m onto each building's 224 x 224 crop grid at 0.5 m (the same window as
  the RGB crop; RGB untouched). The before image gets the pre-storm stack (mean power of the 7 pre-storm dates), the
  after image the post-storm stack (mean of 10-02, 10-07, 10-19). Scaling: (dB + 25) / 25 (about -25..0 dB -> 0..1).
  Optional channel D: the ARIA DPM intensity (Addendum 8) interpolated the same way, on the after image only (zeros
  on the before image, since the DPM is itself a change product).
- Arms (ft.py, same LP-FT recipe, folds, seed, epochs and lr as ft_EC / ft_EB): `ft_ES` = E:S (primary),
  `ft_ESD` = E:S + E:D. Compared with `ft` (0.609) and lp_LB (0.636) by paired bootstrap on 4-class macro-F1 and major
  F1. The extra channels enter through the zero-initialised conv, so step 0 equals the RGB model.
- Expectation: earlier SAR results (Addenda 6-8) suggest little or no gain; this arm tests whether the network can
  use the spatial pattern that per-building means throw away (debris fields, water next to the house).
- POST HOC (2026-11-30 18:50, `sar_clouds_buildings.py`, `out/sar/clouded_buildings.png`, `sar_vs_buildings.png`):
  (1) Under clouds: the 45 clouded / missing-before buildings are mostly Boone's beachfront commercial / hotel strip.
  SAR there is valid (no cloud effect) and does show change at the damaged ones (VH +4.4, +3.0, +2.4 dB at #8, #171,
  #281), but the strip brightens broadly (clouded no-damage median VH change +0.55 dB vs -0.02 dB elsewhere; #19 minor
  +1.9), and the sign is opposite to the island-wide pattern (destroyed houses lose VH), so the model, trained mostly
  on clear residential buildings, cannot use it there; the DPM does not separate them either (damaged 0.13-0.46 vs
  clouded no-damage median 0.17, #70 no damage 0.59). ft_ES vs ft on these 44: accuracy 0.568 vs 0.591.
  (2) SAR vs buildings (65,582 10-m cells in development crops, pre-storm stack): building share correlates weakly
  with backscatter (VV r = 0.16, VH r = 0.22); cells >= 50 % building vs building-free land AUC 0.63 (VV) / 0.68 (VH);
  median VH -14.2 dB (no building) vs -13.1 dB (> 50 % building). Only mid-rise / large buildings stand out (bright
  double-bounce blobs); single-family houses are barely distinguishable at 10 m.
- POST HOC alignment check (2026-11-30 19:30, `sar_alignment.py`, `out/sar/alignment*.png`): Microsoft footprints vs
  Sentinel-1 pre-storm stack, normalised cross-correlation over +-60 m at 2 m: one clear peak at 5 m west / 12 m north
  (VV and VH agree; NCC 0.285 vs 0.272 at zero), about 1.3 SAR pixels. The westward part is expected (ascending
  pass looks east-north-east; wall double-bounce and layover sit on the sensor-facing side); the north part is within
  Sentinel-1 RTC / Maxar geolocation tolerance. Coastline and canals overlay the dark water edges by eye; a water
  cross-correlation is not usable (wind-roughened Gulf / bay brighter than canals). Verdict: aligned to about one
  SAR pixel; not a cause of the weak SAR results. ft_ESD (S + DPM channels) = 0.624 (ft 0.609, ft_ES 0.634).

## Addendum 10 (2026-11-30 20:40): Stage 5, the single DIRT test read, protocol fixed before any DIRT label is read
User's go: "I want to run numbers 1 through 10" (item 6 = the DIRT test read), 2026-11-30.
- Training: every arm is refit ONCE on all three development areas (Boone + LCSO + TFD, 1,077 damage-labelled
  buildings + the 6-class extras as before) with the same recipe as its CV twin, then predicts DIRT once.
  LP arms: C chosen by the same inner leave-one-area-out over the three development areas. FT arms: ft.py
  run_fold with tr = all development, te = DIRT, same config (10 epochs, seed, lr, LP-FT, class weights).
  All DIRT probabilities are written first (`out/dirt/<arm>.npy`); labels are read only in the scoring step, once.
- Primary family (Stage 5 as planned; Holm-corrected, 5 comparisons, paired bootstrap 2,000 resamples of DIRT
  buildings, seed 662, 4-class macro-F1 difference + exact McNemar on correct / incorrect):
  lp_LB vs lp; ft_S4 vs ft; ft_S4_noEB vs ft; ft_S4_noLC vs ft; ft_S4_noXC vs ft.
  Baselines lp and ft are reported with their own 95% CIs.
- Secondary, declared now (not in the Holm family, reported as such): ft_ES (SAR pixel channels, Addendum 9);
  HOT zero-shot on DIRT with its default rule and with the Addendum-3 cut-offs refit on all three development areas;
  binary damaged vs intact on DIRT for bin_lp and bin_ft (refit on all development buildings), accuracy and AUC,
  plus HOT. Per-class F1, confusion matrices, 3-class (major + destroyed merged) per the Labels section.
- After this read DIRT is spent: any later change is post hoc. Lock file `out/DIRT_TEST_READ.json`.

## Addendum 11 (2026-11-30 21:10, before running): cloud augmentation, can SAR stand in for a clouded photo?
Post hoc motivation: ft_ES did not help the 44 clouded buildings; 96% of training buildings have a clear before photo,
so the model never has to rely on SAR. Exploratory (development CV only; DIRT is spent after Addendum 10).
- --cloud-aug p: during fine-tuning, each building's BEFORE RGB is replaced by a uniform white "cloud" (grey value
  1.0, then the usual normalisation) with probability p = 0.3; extra channels (SAR) are left intact.
- --blank-test: after training, the held-out area is predicted twice: as is, and with every before RGB blanked the
  same way (a fully clouded before date) -> oof.npy and oof_blank.npy.
- Arms (same recipe, folds, seed as ft / ft_ES): ft_blk (RGB, no aug), ft_ES_blk (SAR channels, no aug),
  ft_cloudaug (RGB, p 0.3), ft_ES_cloudaug (SAR, p 0.3); all with --blank-test.
- Question: under blanking, does ft_ES_cloudaug beat ft_cloudaug (SAR replaces the missing photo)? Paired bootstrap
  of 4-class macro-F1 and major F1 on the blanked predictions; normal predictions reported for the cost of the aug.

## Addendum 12 (2026-11-30 22:10, before any coherence value is computed): layer K, our own InSAR coherence
Data: NASA OPERA L2 CSLC-S1 (co-registered, geocoded Sentinel-1 bursts, 5 m x 10 m posting), ASF, 17 bursts
(track 48 bursts 101106/101107-IW1: 08-03, 08-15, 08-27, 09-20, 10-02; track 121 burst 257903-IW3: 08-08, 08-20,
09-01, 09-13, 09-25, 10-07, 10-19), `data/SAR/opera_cslc/`. Exploratory, development areas only (DIRT is spent).
- Object-based coherence: for each building, gamma = |sum s1 s2*| / sqrt(sum |s1|^2 sum |s2|^2) over the CSLC pixels
  inside the outline + 10 m buffer (the building is its own estimation window; no boxcar blur).
- Per track: coh_pre = mean gamma of consecutive pre-storm pairs; coh_co = gamma of the pair spanning landfall
  (48: 09-20 -> 10-02; 121: 09-25 -> 10-07); dcoh = coh_pre - coh_co (coherence loss, the DPM principle).
  Columns: coh_pre_48, coh_co_48, dcoh_48, coh_pre_121, coh_co_121, dcoh_121 (`coherence.py` -> `data/coh.csv`).
- Reported: single-variable AUCs as in Addendum 8 (damaged vs intact, destroyed vs rest, major vs minor) next to the
  ARIA DPM and amplitude; arms lp_LBK (lp_LB + K, group scaled), binary bin_coh (K alone) and bin_lpK; comparisons
  as in Addenda 7-8 (paired bootstrap vs lp_LB / bin_lp; binary AUC per-fold mean).
- **Addendum 12 results (2026-11-30 22:40):** object-based coherence for all 1,523 buildings (track 48 burst 101107,
  track 121 burst 257903). Single-variable AUC (dcoh_mean = mean coherence loss of both tracks): damaged vs intact
  0.70 (ARIA DPM 0.82, VH amplitude 0.68); destroyed vs rest 0.64 (0.80 / 0.74); major vs minor 0.68 (dcoh_48 0.70;
  ARIA 0.68; amplitude 0.54). Median coherence loss by class: none +0.14, minor +0.19, major +0.30, destroyed +0.23:
  standing-but-broken buildings decorrelate most. lp_LBK 0.639 vs lp_LB 0.636 (+0.003 [-0.030, +0.040]); major F1
  0.295 vs 0.271 (+0.024 [-0.090, +0.148]); destroyed F1 0.942. bin_coh per-fold AUC 0.749; bin_lpK 0.974 vs bin_lp
  0.972. Highest frozen score so far, but not significant.

## Addendum 13 (2026-12-01 00:05, before download / computation): coherence with a long pre-storm baseline (K2)
Motivation: ARIA DPM2 (Apr-Oct baseline) beat our 2-month baseline coherence on damaged vs intact (0.82 vs 0.70).
- Data: 19 more OPERA CSLC-S1 bursts on the two bursts that cover the buildings (T048_101107_IW1, T121_257903_IW3),
  2022-03-29 to 07-27, added to the Aug-Oct set.
- Per building and track (same object-based gamma as Addendum 12): every consecutive pre-storm pair from 03-29 up to
  the last pre-storm date (48: 09-20; 121: 09-25) -> coh_pre_mean, coh_pre_std; the landfall pair as before -> coh_co.
  Columns: dcoh2_t = coh_pre_mean - coh_co; zcoh_t = (coh_pre_mean - coh_co) / (coh_pre_std + 0.05) (a per-building
  standardised loss, the DPM idea); coh_co_t; t in {48, 121} (`coherence2.py` -> `data/coh2.csv`).
- Reported: single-variable AUCs (damaged vs intact, destroyed vs rest, major vs minor) for dcoh2 / zcoh vs K
  (Addendum 12) and ARIA; arms lp_LBK2 (lp_LB + the 6 columns, group scaled), bin_coh2, bin_lpK2; comparisons as in
  Addenda 7-8. Exploratory (DIRT spent).
