# HRC_WHU cloud segmentation: DINOv2 fine-tune vs linear probe (RGB only)

Written 2026-11-21, before any training run or any read of the 30 test images.

## Question
Can DINOv2 ViT-L/14 (reg4, LVD-142M, timm `vit_large_patch14_reg4_dinov2.lvd142m`) with RGB input only beat MSCFF
(Li et al. 2019, ISPRS JPRS 150:197-212, Table 4) on the HRC_WHU test set?

Target (MSCFF, 30 test images): OA 95.99%, recall 94.41%, precision 95.43%, cloud IoU 0.903, F1 0.949.

## Data
- `data/HRC_WHU/data/HRC_WHU/*.tif`, authors' split from `List of training and test data.txt`: 120 train, 30 test.
- Validation: 4 images per land cover (water, barren, snow, urban, vegetation) drawn from the 120 with seed 662 →
  100 train / 20 val. Val picks the epoch; nothing else.
- Test: the authors' 30. Read once, by `hrc_dino.py test`, after both models are frozen.

## Arms (same everything except which weights train)
- **FT**: full fine-tune. AdamW, backbone lr 2e-5, head lr 1e-3, weight decay 0.05, warmup 100 steps then cosine.
- **LP**: linear probe. Backbone frozen, head lr 1e-3, same schedule.
- Head (both): one linear layer, 1024 → 1 logit per 14 × 14 patch token, bilinear upsample ×14 to pixels.
- Input: RGB, uint8/255, ImageNet mean/std. No HSV, edge or texture channels.
- Training: random 448 × 448 crops (8 per training image per epoch), random flips and 90° rotations, batch 4,
  pixel BCE, 15 epochs; keep the epoch with the best val cloud IoU.
- Inference: 448 tiles, stride 224, probabilities averaged where tiles overlap; threshold 0.5 (as in the paper).

## Metrics
Pixels pooled over all 30 test images (paper eqs. 2-6): OA, recall, precision, cloud IoU, F1.
Also per-image IoU, a 95% bootstrap CI (2,000 image resamples, stratified by land cover), and FT − LP paired
bootstrap on the same resamples. "Beats the paper" = pooled IoU and F1 above MSCFF's.
No threshold tuning, TTA or re-runs after the test read; any change after that is reported as post hoc.

## Addendum 1 (2026-11-21, after training FT and LP, before any test read): LP-FT arm
Justin asked for linear probing then fine-tuning (LP-FT; Kumar et al. 2022; Tomihari & Sato 2024), 50 epochs each stage.
Seen before this addendum: validation curves of FT and LP (15 epochs). Test set still unread.
- **Stage 1 (`lpft_lp`)**: the LP arm's recipe, 50 epochs (cosine over 50); keep the epoch with best val IoU.
- **Stage 2 (`lpft`)**: the FT arm's recipe, 50 epochs (cosine over 50), head initialised from stage 1's saved head
  instead of at random. Keep the epoch with best val IoU.
- Same seed, data, val split, crops, batch, threshold, fp32. The test run scores FT, LP and LP-FT together, once.
- **Change before any LP-FT result was seen (2026-11-21):** Justin asked to optimise for this machine. Benchmark
  (`bench/bench.py`, M5 Max 40-core GPU): bf16 autocast is 3.1x faster for LP steps, 1.7x for FT steps, 3.3x for
  inference; batch size and attention kernel gave nothing extra. Both LP-FT stages therefore run with bf16 autocast
  on the forward pass (fp32 weights, optimiser and loss). FT and LP ran in fp32. The test scores each arm in the
  precision it was trained in (`amp` in its config.json). The first LP-FT launch was stopped after <1 epoch for this.

## Addendum 2 (2026-11-21, during LP-FT stage 2 at epoch ~7, before any test read): low-LR LP-FT arm (`lpft_lowlr`)
Seen before this addendum: FT and LP curves, LP-FT stage 1 (best val IoU 0.801) and stage 2 epochs 1-6 (big swings,
epochs 1-2 at 0.75 / 0.67, best 0.867). Justin asked for an exploratory run with a gentler fine-tune. Stage 2 only;
it starts from the same stage-1 head (`out/lpft_lp/best.pt`). Changes from `lpft`, all four together:
1. backbone peak lr 1e-5 (was 2e-5);
2. head lr 1e-4 (was 1e-3);
3. layer-wise lr decay 0.75: last of the 24 blocks and the final norm at 1e-5, each block below x0.75, embeddings
   (patch, cls, register, position) one step below block 0 (~1e-8);
4. warmup 200 steps = 1 epoch (was 100).
Everything else as `lpft` (50 epochs, cosine, bf16, seed, crops, batch, val split, best-val-IoU epoch kept).
This is a fourth arm; all arms are scored together in the single test read. Because the four changes go in together,
a difference from `lpft` cannot be pinned on any one of them.

## Addendum 3 (2026-11-21, after all four arms finished, before any test read): decoder arm (`dec_lp` -> `dec_ft`)
Justin asked to try the suggestions for closing the gap to MSCFF. Seen before this addendum: validation curves of all
arms, and an error-location check on `lpft_lowlr`'s saved model over the 20 val images
(`analysis/error_location.py`): pixels within 16 px of the expert cloud boundary are 18% of pixels but hold 88% of
missed cloud and 69% of false cloud; 20% of false cloud is >32 px from any boundary (bright ground / snow).
So the limit is the 14 px patch head. Changes, all together (a gain cannot be pinned on one of them):
1. **Decoder head** instead of the linear patch head: DINOv2 blocks 6, 12, 18, 24 (normed, 1/14 res) -> 1x1 conv to
   256 -> fused with a shallow conv stem on the RGB crop at 1/4, 1/2 and full resolution (GroupNorm, GELU) -> 1 logit
   per pixel. 2.45M parameters.
2. **LP-FT for the decoder**: stage 1 (`dec_lp`) trains the decoder on the frozen backbone, 20 epochs, lr 1e-3;
   stage 2 (`dec_ft`) fine-tunes everything from stage 1's saved decoder, 50 epochs.
3. **Milder layer decay 0.9** (was 0.75): block 1 at ~9e-7 instead of ~1e-8, so early layers can adapt.
4. **EMA of the weights**, decay 0.999 (~5-epoch horizon), updated every step; validation scores and the saved
   checkpoint use the averaged weights.
Unchanged from `lpft_lowlr`: backbone lr 1e-5, head lr 1e-4, 1-epoch warmup, cosine over 50 epochs, bf16, batch 4,
8 crops/image, seed, val split, threshold 0.5, best-val-IoU epoch kept. `dec_ft` joins the single test read.

## Addendum 4 (2026-11-23, planned, NOT YET RUN, before any test read): classical image-processing features
Justin asked whether DINOv2 was ever given the classical features from `Fall2026/final.ipynb` as extra inputs. It
was not: every arm above is RGB only. Three arms to test it, meant for an overnight run some days after the
presentation. Seen before this addendum: validation curves and best-val scores of every arm above (best: `lpft`
0.885, `lpft_lowlr` 0.878, `dec_ft` 0.870, `ft` 0.883, `lp` 0.792); no random-forest result yet. Test still unread.

**Classical features** (as built in `final.ipynb`'s `formatter()`, 12 maps on top of RGB): histogram-equalised,
CLAHE (clip 2, 8x8 tiles), CLAHE-of-CLAHE + 11x11 Gaussian blur, dark channel (15 px window), Canny (0, 85) on the
raw / equalised / CLAHE / blurred maps (4), Laplacian |.|, Sobel |x| OR |y| on the raw / equalised / CLAHE maps (3).
The duplicate `blurred` / `gaussianBlurred` column counts once. Note: `final.ipynb` splits an RGB image into
`h, s, v`, so its "hue / saturation / gray" columns are really R / G / B and every derived map is computed from
the **blue** channel. Keep that as is (it is the feature set the random forest uses) and name it correctly here.
For the DINOv2 arms the maps are computed once per **full** image at load (not per crop, so CLAHE / equalisation
see the whole image), scaled /255, and cropped, flipped and rotated together with the RGB and mask. All maps are
unchanged in meaning under 90° rotations and flips (Sobel |x| OR |y| is symmetric in x and y).
DINOv2 arms use the full 720-row images like every arm above; the random forest uses the top 650 rows,
columns 0:1280 (`urban_1`, `urban_2` are 1328 wide).

**Arm A, `stack_rf` (stacking; no GPU training, ~15 min).** Does a random forest on the classical features gain
anything from DINOv2's output, and does DINOv2 gain from the classical features?
- Inputs per pixel: the 15 `final.ipynb` features (minus duplicate) + the cloud probability of `lpft`'s saved model
  (highest val IoU; sliding-window inference as in the test).
- DINOv2 trained on the 100 training images, so its probabilities there are overconfident; the stacker is
  therefore fitted on the **20 val images only**, 5-fold cross-validation grouped by image: fold k holds out the
  k-th val image (sorted name order) of each land cover, so every fold has one image per cover.
- Compared on the same folds, pixels pooled over all 20 images: (i) RF, classical features only, (ii) RF,
  classical + DINOv2 probability, (iii) DINOv2 alone at threshold 0.5. RF: 100 trees, `min_samples_leaf=20`,
  `max_samples=0.1`, `n_jobs=8`, seed 123.
- Caveat: arm A is scored by cross-validation on val, not by the single test read, so it is not comparable to
  MSCFF. It answers "do the features add information", not "does it beat the paper".

**Arm B, `dec_lp_cls` -> `dec_ft_cls` (decoder stem gets the classical maps; ~2 h).** The decoder's full-resolution
conv stem is where per-pixel detail enters, and its far-field false alarms on bright ground / snow are the open
problem from Addendum 3 (dark channel is a standard haze/cloud cue).
- Only change from `dec_lp` -> `dec_ft`: the stem's first conv takes 3 + 12 channels instead of 3. Both stages are
  re-trained (stage 1, 20 epochs, ~12 min; stage 2, 50 epochs, ~1 h 50 min), every other setting identical
  (layer decay 0.9, EMA 0.999, bf16, seed, crops, batch, val split, best-val-IoU epoch).
- Compare with `dec_ft` (val 0.870); rerun `analysis/error_location.py` to see whether far-field false cloud drops.

**Arm C, `lpft_lowlr_cls` (DINOv2 patch embedding widened to 3 + 12 channels; ~1 h 40 min).**
- Patch-embedding conv widened from 3 to 15 input channels; the 12 new channels' weights start at **zero**, so at
  step 0 the model is exactly the RGB model. Stage 1 is unchanged by this (frozen backbone, zero weights), so
  stage 2 starts from `out/lpft_lp/best.pt` like `lpft_lowlr`.
- Only change from `lpft_lowlr`: the new channel weights train at lr 1e-4, weight decay 0.05, **outside** the
  layer-wise decay (under decay 0.75 the embedding sits at ~1e-8 and the new weights would never move). The
  pretrained RGB weights keep their decayed rate.
- Compare with `lpft_lowlr` (val 0.878).

**Rules.** Each arm is logged here before it trains (this addendum) and keeps the best-val-IoU epoch. B and C join
the single test read only if they finish before it; if the test has already been read, they are reported as post
hoc. Overnight order: A (minutes), then C, then B, all under `caffeinate -i -s`, ~4 h total.

## Addendum 5 (2026-11-29, planned, NOT YET RUN, before any test read): all insertion points for the extra layers
Justin wants the cloud DINOv2 to get extra feature layers too, tested at every place information can enter, like the
Ian damage plan (`experiments/ian_dino_layers/PLAN.md`). HRC_WHU has RGB only (no SAR, no building masks), so the
extra layers are the classical maps of Addendum 4, in three groups: **K1** contrast (equalised, CLAHE, blurred CLAHE),
**K2** edges (4 Canny, Laplacian, 3 Sobel), **K3** dark channel. Seen before this addendum: as in Addendum 4, plus
the YOLO26x-seg cloud model's val pixel IoU (0.761, run `hrc_cloud-2`). Test still unread.
Insertion points (Addendum 4 already covers **E** = arm C, the decoder stem = arm B, and stacking = arm A):
- **Arm D, `lp_cls_late` (frozen backbone; minutes).** Late fusion for segmentation: each patch token is concatenated
  with the 14x14-patch means of the extra maps before the linear head. Every subset of {K1, K2, K3} (7 arms) against
  `lp` (val 0.792), same 15 epochs and settings as `lp`. Exploratory screening: which groups carry information.
- **Arm E-subsets.** If arm D shows a group adds nothing, arm C (patch embedding) is also run with only the groups
  that helped, so arm C is not judged only with all 12 maps at once.
- **Arm X, `lpft_lowlr_aux` (auxiliary target).** `lpft_lowlr` plus a second linear head predicting the patch-mean dark
  channel during training only (loss weight 0.1); inference unchanged. Compare with `lpft_lowlr` (val 0.878).
Rules as in Addendum 4: logged before training, best-val-IoU epoch kept, single test read only on the user's go;
arms finished after the test read are reported as post hoc.

## Addendum 6 (2026-11-30 ~00:10, user's go, BEFORE the test read): the single test read
- Justin: "go ahead and run the hrc cloud test". Addenda 4 and 5 were never run; any arm trained after this read is
  post hoc.
- One read of the 30 authors' test images, all frozen models together, nothing tuned after:
  - DINOv2 arms `ft`, `lp`, `lpft`, `lpft_lowlr`, `dec_ft` via `hrc_dino.py test` (threshold 0.5, as pre-registered;
    the only code change: per-image counts are also saved, for the joint comparison).
  - YOLO26x-seg cloud models at their val-chosen cut-offs (fixed before this read): `hrc_cloud-2` best.pt conf 0.02,
    `hrc_cloud_fixed` best.pt conf 0.03, `hrc_cloud_avg` (mean-pool SPPF) best.pt conf 0.05; pixels as in
    `Fall2026/eval_yolo_cloud.py` (any instance >= cut-off), against the original ReferenceMask.
- Scores pooled over the 30 images (OA, recall, precision, IoU, F1) beside MSCFF (Li et al. 2019 Table 4);
  bootstrap 95% CIs (resampling images within cover type, 2000, seed as hrc_dino.py) for each model's IoU and for
  the paired IoU differences between all models (`joint_test.py`).

## Addendum 7 (2026-11-30 ~00:30, AFTER the test read -> post hoc): LP-FT with a decoder added at fine-tuning
- Justin: retrain the linear probe, then fine-tune with a decoder, like the LP-FT paper but adding the decoder.
  (`dec_ft` differed: its "probe" stage trained the decoder itself, not a linear head.)
- `lpdec_lp`: the paper's LP stage = linear head on the frozen backbone, exactly `lpft_lp`'s settings (50 epochs,
  bf16, head lr 1e-3, seed 662); retrained, also a reproducibility check against `lpft_lp`.
- `lpdec_ft` (head `lindec`): output = the probe's upsampled linear logit + a decoder refinement (the `Decoder` of
  Addendum 3) whose output conv starts at zero, so step 0 = the probe model (checked: max difference 2e-6 on a val
  tile). Fine-tune settings as `dec_ft`: 50 epochs, bf16, backbone lr 1e-5, layer decay 0.9, head + decoder lr 1e-4,
  warmup 200 steps, EMA 0.999, best-val-IoU epoch kept.
- Scored on validation against `lpft` / `lpft_lowlr` / `dec_ft`. The test set has been read (Addendum 6), so any test
  score for this arm is post hoc and only on Justin's explicit go.
- Justin (00:35): "post hoc is fine". After `lpdec_ft` trains, it gets one post hoc test score (`hrc_dino.py posthoc
  --name lpdec_ft` -> out/posthoc_lpdec_ft.json) with paired IoU differences against the five pre-registered arms;
  reported as post hoc.
