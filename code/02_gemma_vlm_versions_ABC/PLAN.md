# changeDetection: a trained VLM for building damage change detection (pre-registration, 2026-12-01 21:10)

Fixed BEFORE any training run. Course: GGS 662 (demo 2026-12-02, paper 2026-12-07). Scope: DINO + Gemma only.

## Data
- Hurricane Ian, Fort Myers Beach; Maxar before 2022-01-21 / after 2022-09-30; CRASAR-U-DROIDs footprints + labels.
- Development: Boone, LCSO, TFD, 1,077 buildings with a damage class (603 none / 352 minor / 34 major / 88 destroyed).
- DIRT (439 buildings) = sealed test, read once together with the existing DIRT family (test_dirt.py) after the
  VLM arms are predicted. VLM arms are SECONDARY DIRT arms (outside the Holm family).
- Input per building: two 448 px crops (112 m, central part of the 224 m context), building outline in yellow.

## Arms
- **V0 zero-shot**: Gemma 4 12B, no training (same prompt and scoring) - the floor.
- **VA (fine-tuned Gemma)**: Gemma 4 12B QAT 4-bit (mlx-community/gemma-4-12B-it-qat-4bit), LoRA on the language
  model (vision tower frozen), SFT target `{"label": "<class>"}`, completions-only loss. Rank 16, alpha 32, lr 1e-4,
  2 epochs, batch 1 x grad-accum 4, seed 662. Rare classes oversampled in training (major x6, destroyed x3);
  5% of training buildings held out as validation (loss only).
- **VB (DINO -> Gemma)**: frozen DINOv2 ViT-L/14 patch tokens (before, after) -> trained MLP projector -> Gemma 4
  12B (+ LoRA), replacing Gemma's own vision tokens. Same target, folds and schedule. Built after VA is running;
  dropped from the demo if not working by 2026-12-02 morning (reported as not completed).
- **GRPO** (reward = correct class) on the better arm: only if VA/VB finish in time; otherwise future work.

## Evaluation (identical to ian_dino_layers / ian_vlm)
- Leave-one-area-out (train on 2 areas, test on the 3rd); out-of-fold probabilities for all 1,077 buildings.
- Prediction = argmax of the 4 class-token probabilities after the prefix `{"label": "` (one forward pass).
- Primary: 4-class macro-F1. Secondary: per-class F1, accuracy, binary damaged (major+destroyed) vs intact AUC.
- Comparisons: lp_LB (0.636), ft_ES (0.634), Gemma 4 31B zero-shot (0.316), HOT; paired bootstrap 2,000, seed 662.
- Demo model: VA trained on all development data (all_dev); the demo shows held-out-fold predictions only.

## Amendment 1 (2026-12-01 22:20, before any training run)
- Gemma 4 12B is `gemma4_unified`: encoder-free (16 px patch embedder + 3x3 pooling, ~15M params; the LM does
  the vision). VA therefore also trains the patch embedder (`--train-vision`). VB replaces that patch embedder with
  frozen DINOv2 tokens: the comparison is raw patches vs DINOv2 encoder into the same LM.
- mlx-vlm training fails with two images per example on gemma4_unified (shape bug), so VA (and V0) use ONE image:
  before | 16 px white gap | after (912 x 448), prompt says LEFT = before, RIGHT = after. VB keeps two DINO blocks.

## Amendment 2 (2026-12-01 22:05, before the full VA / VB runs were scored)
- VA: `--train-vision` matched no module names on gemma4_unified (its patch embedder is `vision_embedder`), so VA
  = LoRA (rank 16) on the language model only; the patch embedder stays at its pretrained weights. For an
  encoder-free model the LM is where the visual processing happens, so this is still a trained VLM.
- VB: for speed, DINO's 16x16 patch grid is average-pooled 2x2 -> 8x8 = 64 tokens per image (128 per building),
  and the loss uses logits for the answer tokens only. Projector: LayerNorm -> Linear(1024, 3840) -> GELU ->
  Linear(3840, 3840) + learned before/after tag; Adam lr 2e-4 cosine -> 2e-5, LoRA rank 16 on the LM.

## Amendment 3 (2026-12-01 21:55): VB restarted
- First VB fold_TFD run (lr 2e-4, no clipping) diverged: training loss flat at ~2.25 from step 50 (VA ~0.27).
  Stopped before scoring (log kept: logs/vlmB_fold_TFD.train.diverged_lr2e-4.log). Restarted all VB folds with
  lr 1e-4 (same as VA) and gradient-norm clipping at 1.0. Nothing else changed.

## Amendment 4 (2026-12-01 22:10): VB projector redesigned after a second divergence
- Run 2 (lr 1e-4, clip 1.0) also diverged (gradient norm 1,122 at step 50, loss 4.0). Cause: the projector's
  output scale was unbounded relative to what the LM expects. New projector mirrors Gemma's own patch embedder
  and reuses its PRETRAINED, frozen tail: DINO -> LayerNorm -> Linear(1024, 3840) -> GELU -> Linear -> LayerNorm
  -> + Gemma's 2-D position embedding (8x8 grid) + learned before/after tag -> Gemma's pos_norm -> Gemma's
  embed_vision. Stability check on 120 training rows: loss 0.18, gradient norm < 2.2. No held-out data was scored
  by either failed run.

## Amendment 5 (2026-12-01 22:15): VA stopped after fold TFD (result reported, not hidden)
- VA fold_TFD (282 held-out buildings): identical class probabilities for every building (std <= 0.002) equal to
  the oversampled training class mix [0.37, 0.29, 0.12, 0.22]; macro-F1 0.159 (all "no damage"), damaged-vs-intact
  AUC 0.50. lp_LB on the same buildings: 0.652. The encoder-free 12B with LoRA on the LM collapsed to the label
  prior (the untrained 12B's outputs do vary with the image, so the image reaches the model).
- Remaining VA folds stopped to give the GPU to VB. VA is reported as a fold_TFD result only.

## Amendment 6 (2026-12-01 22:35-23:00): VB v2 (old script kept as src/vlmB_v1_diverged.py)
- Run 3 (redesigned projector + LoRA) also diverged (grad norm 237 at step ~89). Two defects found:
  (1) the answer ended with `<eos>`, which Gemma 4 never emits at the end of a turn (it uses `<turn|>`): 18 nats
  of unlearnable loss per example; fixed. (2) the patch grid alone never told Gemma WHICH building is the target
  (no outline in DINO tokens). VB v2 input = 3 building tokens (DINO patches pooled over the outline: before,
  after, after-before; the lp_LB features) + 32 context tokens (4x4 grid, before and after) = 35 tokens.
- Training is now staged as in LLaVA: stage 1 = Gemma fully frozen, projector only (AdamW lr 1e-3, warmup 30,
  cosine, clip 1.0, 3 epochs); stage 2 = + LoRA rank 16 on the LM at lr 2e-5, initialised from stage 1.
- Stage 1, fold TFD (held out, 282): damaged-vs-intact AUC 0.892, macro-F1 0.342 (predicts only none/destroyed;
  train accuracy was still rising at the end: 0.2 -> 0.63 in the last epoch). lp_LB on the same fold: 0.652.
- Next, both from the stage-1 weights, fold TFD first: s1b = 6 more projector-only epochs (lr 5e-4);
  s2 = LoRA stage (3 epochs, lr 2e-5). The better of the two on TFD's 5% validation... NOTE: no validation scoring
  exists in the script, so the choice between s1b and s2 is made on the TFD held-out fold and is therefore
  optimistic for TFD; the other two folds (Boone, LCSO) are then run with the fixed recipe and are clean.

## Amendment 7 (2026-12-01 23:25): VB recipe fixed after the TFD comparison
- Fold TFD (282 held out): s1b (projector only, Gemma frozen, 3 epochs lr 1e-3 + 6 epochs lr 5e-4) macro-F1 0.570,
  AUC 0.932, all four classes used. s2 (LoRA stage, 3 epochs lr 2e-5) macro-F1 0.352, AUC 0.886, two classes
  only. lp_LB on the same fold: 0.652.
- Fixed recipe for the remaining folds = s1b (no LoRA). As noted in Amendment 6 the choice was made on TFD's
  held-out data, so TFD's 0.570 is optimistic; Boone and LCSO are run once with the fixed recipe.

## Amendment 8 (2026-12-01 23:55): comparisons requested by the student, logged before any of them is run
Question: does the size of Gemma, or retraining its vision side, matter once DINOv2 does the seeing?
All on fold TFD first (282 held-out houses; 12B reference there = 0.570 macro-F1 / 0.932 AUC, lp_LB 0.652 / 0.949).
- C1  DINOv2 -> projector -> FROZEN Gemma 4 31B (mlx-community/gemma-4-31b-it-4bit). Same 35 tokens, same prompt,
      same schedule as VB s1b (3 epochs lr 1e-3 + 6 epochs lr 5e-4). The projector ends in the 31B's own frozen
      embed_vision; a learned 4x4 position table replaces the 12B's patch-position embedding (the 31B keeps its
      positions inside its vision tower, which VB bypasses).
- C2  Gemma 4 31B with its OWN vision encoder, no training (already measured over all areas: 0.316; TFD subset
      reported from the same predictions).
- C3  Gemma 4 31B, LoRA on its vision encoder, Gemma frozen, trained through the answer. First a 10-step timing
      probe; run on TFD only if a fold fits in one night, otherwise reported as "not feasible on 64 GB" with the timing.
- C4  Version A retry on the 12B: 40 m crop, lr 2e-5 with warm-up, patch input unfrozen.
Order after the VB all_dev model: C1, C3 probe, C4, then C3 if feasible. TFD was used to choose the VB recipe, so
all of these TFD numbers are comparable with each other but optimistic as absolute scores.

## Amendment 9 (2026-12-01 23:58): the three "eyes" (student's framing), logged before C1-C5 are run
The comparison is which vision front-end Gemma reads damage through:
  E1 encoder-free   Gemma 4 12B raw patches. Have: Version A (LoRA, collapsed, TFD 0.159 / AUC 0.50). Plus C4 retry.
  E2 DINOv2         Version B: DINOv2 -> projector -> frozen Gemma. Have 12B (TFD 0.570 / 0.932). Plus C1 on the 31B.
  E3 Gemma 31B's own vision encoder (27-layer ViT):
       C2 no training (measured, 0.316 over all areas);
       C5 SAME recipe as Version B but with the 31B encoder's features in place of DINOv2: frozen encoder, patch
          features pooled over the house outline (before, after, change) + 4x4 context, trained projector, frozen 31B.
          This is the like-for-like test of the encoder: only the source of the 35 tokens differs from C1.
       C3 LoRA on the encoder through frozen Gemma, only if the timing probe says a fold fits in a night.
Like-for-like pairs: C1 vs C5 (DINOv2 vs Gemma's encoder, same LM, same training); VB-12B vs C1 (LM size, same eyes).

## Amendment 10 (2026-12-02 00:00): 12B first (student's instruction); order and one added test
- The presentation (2026-12-02) uses Gemma 4 12B only. C1, C3, C5 (31B) are deferred to the paper; the 31B download
  continues but no 31B training runs until the 12B table is complete.
- 12B table, fold TFD: untrained 12B on 48 m crops (out/vlm0_48); Version A retry (out/vlmA2, C4);
  clean LoRA test = both arms from the 9-epoch projector, 3 more epochs at lr 5e-5, projector only (out/vlmB_c_proj)
  vs projector + LoRA rank 16 (out/vlmB_c_lora). The earlier s2 vs s1b comparison had unequal budgets and is not
  evidence about LoRA.
- Added breakdown for every arm (computed for lp_LB and VB before any new arm was scored): AUC for damaged vs intact,
  any damage vs none, major vs minor, major+destroyed vs minor, destroyed vs major. lp_LB all areas:
  0.95 / 0.79 / 0.81 / 0.94 / 0.95. Question from the student: can Gemma with pixels help on the two weak rows?

## Amendment 11 (2026-12-02 00:05): "Can Gemma assist DINO on severity?" Fixed before any Gemma answer is collected
- Arm G: UNTRAINED Gemma 4 12B on the 48 m before|after crop answers five yes/no questions taken from the Joint
  Damage Scale definitions, one forward pass each, P(yes) from the first answer token after `{"answer": "`:
  q_roof_intact, q_partial_collapse, q_gone, q_debris, q_roof_changed; plus its four class probabilities (same prompt
  as Version A). All 1,077 development houses; no labels are shown to Gemma; DIRT not touched.
- Test (stacking, leave-one-area-out): second-stage multinomial logistic regression (C = 1, class_weight balanced,
  standardised inputs) on (a) lp_LB out-of-fold log-probabilities only, (b) the same + Gemma's 9 numbers.
  Primary: macro-F1 difference (b) - (a), paired bootstrap 2,000, seed 662. Secondary: AUC major vs minor and AUC
  any damage vs none, same bootstrap. Also reported: Gemma's 9 numbers alone (c), and each question's own AUC.
- Reading: a positive, significant (b) - (a) on the secondary AUCs = Gemma assists on severity. Anything else = no
  evidence that it does at this resolution.

## Amendment 12 (2026-12-02, 00:10, before Boone and LCSO are scored): combining version B with the DINOv2 probe

Question from Justin: can version B be combined with the DINOv2 model. Logged before any combined score is computed.

- Arms, all on the 1,077 development houses, out-of-fold:
  - (a) lp_LB alone (reference).
  - (b) version B s1b alone.
  - (c) AVG: mean of lp_LB and version B s1b class probabilities, argmax. No fitted parameters.
  - (d) STACK: multinomial logistic regression (C=1, class_weight balanced) on log-probabilities of both
    models (8 inputs), fitted leave-one-area-out on the two training areas' out-of-fold predictions.
- Metrics: 4-class macro-F1 and the five AUC rows of Amendment 10.
- Test: paired bootstrap over buildings, 2,000 resamples, seed 662, on (c)-(a) and (d)-(a).
- Status: SECONDARY, exploratory, outside the Holm family. Not a DIRT arm unless added by a later amendment
  before the DIRT read.
- Caveat fixed in advance: TFD was used to choose the s1b recipe (Amendment 7), so TFD's share is optimistic.
  Version B's training-area predictions used by STACK come from models that did not train on those houses
  (each house is scored only by the fold that held its area out).
- Expectation written before scoring: small or no gain, because both arms read the same DINOv2 features.

## Amendment 13 (2026-12-02, 00:16, before any run): Gemma 12B on raw pixels through its own built-in projection (arm A3)

Requested by Justin: test Gemma 12B looking at the pixels itself, using the 2D projection modules it already has.

- What the built-in projection is (read from the weights): each 48x48x3 patch (6,912 numbers) -> patch_ln1 ->
  patch_dense (6,912 -> 3,840) -> patch_ln2 -> + 2D position table -> pos_norm -> embed_vision projection
  (3,840 -> 3,840). About 41M weights plus an 8.6M position table. No attention layers before the language model.
- Arm A3 (projection-only): the direct counterpart of version B's recipe. Train ONLY this built-in projection
  (patch_dense and the embed_vision projection de-quantised to full precision; norms and position table unfrozen).
  Language model frozen, no LoRA. Same data as the A2 retry: 48 m before|after pair crops, fold TFD.
  AdamW lr 1e-4 (pretrained weights, so 10x below version B's cold-start projector), warm-up, cosine, clip 1.0,
  accumulation 4, 6 epochs, <turn|>. Collapse check every 100 steps. Output out/vlmA3.
- Three levels of "Gemma alone" on TFD, all on the same 48 m crops:
  1. untrained (out/vlm0_48); 2. A3 projection-only; 3. A2 projection + language LoRA (Amendment 8).
- Queue order changed: zero-shot, then A3, then A2, then the clean LoRA test.
- Reported with the same metrics as every arm (macro-F1, five AUC rows, paired bootstrap vs lp_LB and vs version B s1b).
- Stop rule fixed in advance: if the collapse check shows probability std <= 0.005 on all classes at step 300, stop
  the run and report it as collapsed; no further tuning tonight.
- TFD only tonight; other folds only if A3 beats the untrained score.

## Amendment 14 (2026-12-02, 00:34): severity test result, and one post hoc comparison

Result of Amendment 11 as pre-registered (1,077 houses, LOAO stacker): (b) DINO+Gemma minus (a) DINO:
macro-F1 +0.015 [-0.011, +0.039]; AUC major vs minor -0.028 [-0.080, +0.017]; AUC any vs none +0.047 [+0.031, +0.063].
Gemma only: macro-F1 0.353.

Problem seen after scoring: the pre-registered reference arm (a) re-fits a logistic regression on lp_LB's
log-probabilities across areas, and that re-fit scores macro-F1 0.489, well below lp_LB used directly (0.636).
So (b) beating (a) does not show (b) beats the real DINOv2 probe.

POST HOC (decided after seeing the result, labelled as such wherever reported): compare (b) and (c) with lp_LB's own
out-of-fold probabilities used directly, same houses, same paired bootstrap, same three metrics. No new fitting.

## Amendment 15 (2026-12-02, 00:47): BUG in every raw-image Gemma call; affected results withdrawn and rerun

Found while watching arm A3: training loss was near zero (0.013 per token) while validation answers were one
constant class. Cause: my scripts passed the processor's `attention_mask` to the model as `mask=`. In mlx-vlm's
Gemma 4 language model a supplied mask REPLACES the causal mask in every layer (language.py: `if mask is None:
... else: masks = [mask] * len(layers)`). So Gemma ran with no causal masking.
Confirmed on 6 training rows: with the bug, untrained Gemma's loss on the class word was ~0.00-0.17 (it could read
the answer it was being asked to predict); fixed, it is 1.3-6.3.

Affected (all used `mask=`), now WITHDRAWN and moved to out/_bugged_mask and data/_bugged_mask:
- A3 projection-only training (trained on a leaked answer; killed at step ~200; nothing saved).
- Untrained 12B on 48 m crops, TFD (out/vlm0_48: 0.065).
- The whole severity test of Amendment 11 and its post hoc comparison of Amendment 14 (data/gemma_answers.jsonl).
- Scoring of the first Version A (src/vlm_score.py): the reported 0.159 / AUC 0.50 / identical probabilities.
  Its TRAINING used the mlx-vlm trainer, which I have not shown to be affected; only the scoring is known bad.
- The 6-house untrained check on 112 m crops.
NOT affected: Version B (src/vlmB.py never passes a mask): all vlmB, vlmB_s1b, vlmB_s2 results stand.
The A2 retry never ran, so nothing to withdraw there.

Fix: `attention_mask` is dropped and never passed (src/vlmA2.py, src/vlm_score.py; gemma_assist uses vlmA2).
Check on 12 TFD houses, untrained: answers change with the fix but remain almost all major/destroyed.

Reruns, same pre-registered definitions, nothing else changed:
1. untrained 12B, TFD, 48 m (out/vlm0_48)
2. first Version A adapter re-scored with the fixed scorer (out/vlmA_rescored)
3. severity test, all 1,077 houses (Amendment 11 as written; the Amendment 14 post hoc comparison repeated, labelled post hoc)
4. A3 projection-only (Amendment 13 as written)
5. A2 retry (Amendment 8)
6. clean LoRA test (Amendment 10)

Amendment 15, rerun results (00:52): untrained 12B, TFD, fixed: macro-F1 0.047, every house "destroyed", AUC damaged
vs intact 0.580 (the withdrawn 0.815 was a bug artefact). First Version A re-scored with the fixed scorer: unchanged
conclusion, macro-F1 0.159, AUC 0.500, probabilities identical for all 282 houses ([0.358, 0.279, 0.116, 0.246],
std 0). Whether the mlx-vlm trainer used for Version A has the same mask problem is NOT established; the collapse is
a measured fact, its cause is open. Example house for the deck chosen by rule before looking: among TFD houses whose
true class is minor damage and which Version B s1b calls no damage, the one with the highest P(no damage).

Amendment 11 rerun result (01:22, after the Amendment 15 fix; this replaces the withdrawn numbers):
(b) DINO+Gemma minus (a) DINO, 1,077 houses: macro-F1 -0.023 [-0.046, -0.002]; AUC major vs minor -0.074
[-0.157, -0.006]; AUC any vs none +0.016 [+0.003, +0.029]. Gemma only: macro-F1 0.263.
Post hoc vs lp_LB used directly (0.636): (b) 0.466, diff -0.170 [-0.214, -0.124].
Untrained 12B's answers barely depend on the house: mean P(yes) by true class none/minor/major/destroyed is
roof intact 0.00/0.00/0.00/0.00, partial collapse 0.99 x4, debris 1.00 x4, gone 0.82/0.82/0.83/0.83,
roof changed 0.54/0.56/0.60/0.62. Its 4-class answer is "destroyed" for 1,074 of 1,077 houses.
Conclusion as pre-registered: untrained Gemma 12B does not help DINO with severity.

Amendment 13 result (02:44, A3 projection-only, after the Amendment 15 fix; TFD, 282 houses, 48 m crops):
Stop rule not triggered at step 300 (std [0.097, 0.014, 0.075, 0.048]); run completed 1,444 steps.
macro-F1 0.235 [0.173, 0.303]; minus lp_LB -0.417 [-0.507, -0.325]. Per-class F1 0.63/0.018/0.174/0.118.
AUC damaged vs intact 0.632 (lp_LB 0.953, diff -0.321 [-0.424, -0.223]); any vs none 0.581; major vs minor 0.653.
Predictions: 246 none / 5 minor / 9 major / 22 destroyed. Confusion rows true: [[119,3,2,8],[92,1,5,9],[10,0,2,2],[25,1,0,3]].
Validation checks (39 houses): unstable to step 300, then settles on "no damage" for 37-39 of 39 from step 500.
Reading: not collapsed (answers vary by house), above untrained 12B (0.047, AUC 0.580) and first Version A
(0.159, AUC 0.500), but far below the DINOv2 arms; it finds 3 of 29 destroyed houses. One fold, one seed.

Amendment 16 (02:52, logged before predicting): DIRT prediction for Version B s1b. The all-data model
(out/vlmB_s1b/all_dev: stage 1 3 epochs + s1b 6 epochs on all 1,077 development houses, same recipe as the folds,
finished 02:39, final train accuracy 0.67-0.75) predicts the 439 DIRT houses with `vlmB.py score --fold all_dev
--outdir out/vlmB_s1b`. This reads DINOv2 features only, no DIRT labels. It enters test_dirt.py as a SECONDARY arm
outside the Holm family (macro-F1, CI, difference to lp_LB). No other VLM arm is a DIRT arm: A3, A2, the untrained
12B and the LoRA test are one-fold development results only. The single DIRT read stays a manual step.

Results logged 04:00 (all TFD, 282 houses, after the Amendment 15 fix; one fold, one seed each).
Amendment 8, A2 retry (projection LoRA + language LoRA, 48 m crops, 722 steps): COLLAPSED. Every house "no damage";
macro-F1 0.159 [0.146, 0.172]; AUC damaged vs intact 0.498. Validation probability std <= 0.012 at every check
and 0.000 at step 700. Same outcome as the first Version A.
Amendment 10, clean LoRA test (both continue from out/vlmB_s1b fold_TFD, 3 epochs, lr 5e-5; s1b start = 0.570):
  projector only (vlmB_c_proj): macro-F1 0.554 [0.485, 0.622]; AUC damaged vs intact 0.933; major vs minor 0.645.
  projector + language LoRA (vlmB_c_lora): macro-F1 0.392 [0.362, 0.416]; AUC 0.817; major vs minor 0.420;
  it predicts only "no damage" (257) and "destroyed" (25).
Reading: LoRA on Gemma's language model made Version B worse (0.392 against 0.554, same start, same steps), and both
Version A runs that train LoRA collapse. The only raw-pixel run that did not collapse is A3, which trains no LoRA.
By the rule set in advance (if LoRA does not help, do not retrain Gemma), Gemma stays frozen.
Not tested: a paired CI between c_proj and c_lora; other LoRA learning rates or ranks.

## Amendment 17 (2026-12-05, logged before any 31B run in this folder): Gemma 4 31B through its OWN vision encoder, without and with training

Requested by Justin: the third pair of the with / without training comparison. DINOv2 without and with LP-FT and
the 12B without and with LoRA are done; this is the 31B reading the pixels through its 27-layer vision encoder.
This carries out C2 and C3 of Amendment 8 (E3 of Amendment 9). All on fold TFD (282 held-out houses), the same
48 m before|after pair crops, prompt and scoring as the 12B arms (data/A2_fold_TFD, src/vlm31.py).

- 31B-0 (without training): mlx-community/gemma-4-31b-it-4bit as downloaded. One forward pass per house, class
  probabilities from the first answer token after `{"label": "`. Output out/vlm31_0.
  The earlier 0.316 (ian_vlm, all areas) used different crops and a scorer that was not checked for the Amendment 15
  mask problem, so it is NOT the reference here; this run is.
- 31B-V (vision side trained): LoRA rank 16, alpha 32, no dropout, on every linear layer of the vision encoder and
  on the vision-to-language projection (embed_vision). The language model is frozen and gets no LoRA (rule of
  2026-12-02: Gemma stays frozen). The loss is the answer tokens, back-propagated through the frozen 31B.
  AdamW lr 1e-4, warm-up, cosine to 5%, clip 1.0, accumulation 4, 3 epochs, seed 662, answer ends with <turn|>.
  Collapse check on the validation houses every 100 steps. Output out/vlm31_V.
- Mask: `attention_mask` is never passed (Amendment 15). `mm_token_type_ids` from the processor IS passed: it is
  how the 31B is meant to run (image tokens see each other; text stays causal). Before any scoring, the leak check
  of Amendment 15 is repeated on 6 training rows: the untrained loss on the class word must not be near zero.
- Feasibility rule (from Amendment 8): a 10-step timing probe first. The training runs only if the 3 epochs are
  projected to finish within 10 hours and memory holds on 64 GB; otherwise it is reported as not feasible, with
  the timing, and one smaller run is allowed: 1 epoch, same settings.
- Stop rule (same as Amendment 13): if the collapse check shows probability std <= 0.005 on all classes at step
  300, stop and report as collapsed; no further tuning.
- Reported with the metrics of every arm (macro-F1, five AUC rows, paired bootstrap against lp_LB and Version B
  s1b), next to the 12B pair (untrained 0.047; A3 0.235; A2 0.159). One fold, one seed. TFD chose the Version B
  recipe, so comparisons with Version B on TFD favour Version B. Not a DIRT arm.
- Note (before any score): the encoder's patch input projection (`input_proj`, 1 of 191 linear layers) gets no LoRA
  and stays frozen, because mlx-vlm reads its weight directly and fails on a wrapped layer. The other 190 are wrapped.
- Probe result (2026-12-05, logs/vlm31_probe.log; no held-out house scored): leak check passed (class-word loss on 6
  training rows 0.00 / 7.5 / 13.4 / 0.00 / 22.7 / 2.5: zero only on the two "destroyed" rows, i.e. the untrained
  31B says "destroyed", it does not read the answer). Timing 1.9 s per example, 0.51 h per epoch, 1.5 h for 3
  epochs, 42.8 GB peak. Feasible, so 31B-V runs as written (3 epochs).

## Amendment 18 (2026-12-05, logged before any run): why does LoRA collapse, and can it be prevented?

Requested by Justin. What the existing logs already show (no new run):
- Clean LoRA test (Amendment 10): both arms start from the same Version B weights and LoRA starts as an exact
  no-op, yet after the first 25 steps the class-word training loss is 1.54 with LoRA against 0.40 without
  (train accuracy 0.60 against 0.86). The damage happens during warm-up, at learning rates below 5e-5.
- A2: training loss reaches 0.16 by step 50 and stays there (the level of the class mix alone); validation answers
  never depend on the house at any check. The LoRA weights that were saved are small (mean |B| 5e-4 to 3.5e-3).
So LoRA does not drift into collapse late; it breaks the model's use of the image tokens in the first steps.
Working explanation, to be tested: AdamW moves every one of the 65.6 M LoRA weights by about the learning rate
per step whatever the size of its gradient, and with 4 houses per step that direction is mostly noise.

Diagnosis (src/lora_diag.py), Version B on fold TFD from out/vlmB_s1b, the first 60 steps of the 722-step
schedule of the clean LoRA test, same seed and house order. No held-out TFD house is read: the measures are the
class-word loss on 48 fixed training houses, and the class-word loss and probability spread on the 39 validation
houses, at steps 0, 1, 2, 4, 8, 15, 30, 60.
  P   projector only (reference, the c_proj recipe)
  A   the collapsed recipe: LoRA rank 16 on every linear layer of the language model, one lr 5e-5
  B   as A, LoRA lr 5e-6 (projector stays 5e-5)
  B2  as A, LoRA lr 5e-7
  C   as A, projector frozen (LoRA is the only thing that moves)
  D   as A, LoRA on attention q_proj and v_proj only
Check first: at step 0, A must equal P on every measure (LoRA wrapper is a no-op).
Rule fixed in advance: a LoRA variant "holds" if at step 60 its training-probe loss is within 0.05 of P's and its
validation probability spread (mean std over the 4 classes) is at least half of P's. Among those that hold, the
one with the lowest validation class-word loss at step 60 gets ONE full run (3 epochs, from out/vlmB_s1b, fold
TFD), scored once on the 282 held-out houses and compared with c_proj (0.554) and c_lora (0.392), paired
bootstrap. If none holds, that is the result; any further variant is post hoc and labelled so.
Runs after the 31B queue of Amendment 17 (one heavy job at a time).

## Amendment 19 (2026-12-05, logged before the new score is run): version names and the out-of-the-box / trained table

Names fixed by Justin. Each version gets an out-of-the-box score and a trained score, fold TFD (282 houses):
- Version A = Gemma 4 12B alone (raw pixels). Out of the box: out/vlm0_48 (0.047). Trained: A3 projection only
  (0.235), A2 with LoRA (0.159, collapsed), first Version A with LoRA (0.159, collapsed).
- Version B = Gemma 4 12B reading the DINOv2 results. Trained: s1b (0.570). Out of the box: NEW, out/vlmB_0 =
  the same DINOv2 tokens through the projector at its random starting weights (seed 662), frozen Gemma, no
  training (src/vlmB_zero.py). Version B has no other untrained form, because Gemma cannot read DINOv2 tokens
  without a projector; expected to be near chance.
- Version C = Gemma 4 31B through its own vision encoder (Amendment 17). Out of the box: out/vlm31_0.
  Trained: out/vlm31_V (LoRA on the vision side).
Folder names are not changed. "Version C" here is NOT the C1-C5 list of Amendment 8.

Amendment 17 result, Version C out of the box (2026-12-05 17:17, out/vlm31_0, TFD, 282 houses, one pass):
macro-F1 0.065 [0.038, 0.100]; minus lp_LB -0.587 [-0.658, -0.515]. Predicts 263 destroyed, 19 major, no house
none or minor. AUC damaged vs intact 0.772 (lp_LB 0.953); any vs none 0.658; major vs minor 0.399.
Reading: like the untrained 12B it over-calls damage, but its ranking of damaged against intact houses (0.772) is
clearly better than the untrained 12B's (0.580). The trained score follows.

Amendment 17 result, Version C trained (2026-12-05 19:03, out/vlm31_V, TFD, 282 houses, one fold, one seed):
Not collapsed: validation probability spread 0.04-0.39 at every check, stop rule not triggered, 722 steps, 1 h 43 min,
42.8 GB peak. Final training loss 0.035; validation accuracy 0.77 (39 houses).
macro-F1 0.683 [0.609, 0.744]; per-class F1 0.768 / 0.631 / 0.444 / 0.889; accuracy 200 of 282.
minus lp_LB (0.652) +0.031 [-0.054, +0.111]; minus ft_ES (0.671) +0.012 [-0.067, +0.089]: a tie with the DINOv2 arms.
minus Version B s1b (0.570) +0.113 [+0.022, +0.198]; minus Version C out of the box (0.065) +0.618 [+0.531, +0.688].
AUC damaged vs intact 0.976 (lp_LB 0.953, diff +0.023 [-0.004, +0.056]); any vs none 0.855 (0.799, +0.056
[+0.002, +0.109]); major vs minor 0.842 (0.838); major+destroyed vs minor 0.937; destroyed vs major 0.941.
Confusion, rows true: [[104,25,3,0],[34,64,9,0],[1,4,8,1],[0,3,2,24]].
Checks: no house is shared between training, validation and TFD; training areas are Boone and LCSO only.
Caveats: TFD only; the Version B recipe was chosen on TFD, which favours Version B, not Version C; 14 major houses
in TFD. Boone and LCSO folds are not run, so there is no all-area number to set against lp_LB's 0.636.
For Amendment 18: LoRA on the VISION side with the language model frozen did not collapse (11.2 M LoRA weights,
lr 1e-4). Every collapsed run had LoRA on the language model.

## Amendment 20 (2026-12-05 19:10, logged before either run): Version C on the other two areas

Version C trained scored 0.683 on TFD, so the other two folds are run to get an all-area number comparable with
lp_LB's 0.636. Folds Boone and LCSO, both out of the box (out/vlm31_0) and trained (out/vlm31_V), with exactly the
Amendment 17 recipe: nothing is changed or tuned, same stop rule. Then all 1,077 development houses are reported
out-of-fold with the usual metrics and paired bootstrap against lp_LB, ft_ES and Version B s1b.
Queued after the LoRA diagnosis of Amendment 18. Still not a DIRT arm; adding it to the DIRT read would need its
own amendment and an all-data model.

Amendment 19 result, Version B out of the box (2026-12-05 19:04, out/vlmB_0, TFD, 282 houses): macro-F1 0.047
[0.032, 0.061]; every house "destroyed"; AUC damaged vs intact 0.572. As expected, an untrained projector gives
Gemma nothing to read. Trained (s1b): 0.570.

Amendment 18 diagnosis result (2026-12-05 19:18, out/lora_diag, logs/lora_diag_*.log; no held-out house read).
Step 0: A equals P on every measure, so the LoRA wrapper is a no-op at the start. Then (training-probe class-word
loss / validation spread / validation predictions none-minor-major-destroyed):
  step      P (no LoRA)        A (lr 5e-5)            B (LoRA lr 5e-6)     B2 (LoRA lr 5e-7)    D (q,v only, 5e-5)
  0         0.32 / 0.23        0.32 / 0.23            0.32 / 0.23          0.32 / 0.23          0.32 / 0.23
  8         0.34 / 0.22        0.44 / 0.33            0.35 / 0.22          0.34 / 0.22          0.50 / 0.23
  15        0.42 / 0.21        2.33 / 0.24            0.48 / 0.23          0.44 / 0.20          1.54 / 0.13
  30        0.40 / 0.21        1.39 / 0.003 [0,0,0,39]  0.35 / 0.28        0.37 / 0.22          0.83 / 0.25
  60        0.41 / 0.22        1.30 / 0.002 [39,0,0,0]  0.69 / 0.34        0.33 / 0.24          1.25 / 0.04
Validation class-word loss at step 60: P 0.72, A 1.32, B 1.82, B2 0.78, D 1.33.
What it shows:
- The collapse is reproduced in 30 steps and it is a step-size problem. The mean size of the LoRA B weights equals
  the sum of the learning rates so far (A: 7.8e-5 at step 8, 5.3e-4 at step 30; B2: 2.3e-5 at step 60): AdamW moves
  every LoRA weight by the full learning rate each step, all in a consistent direction, in all 328 layers at once.
  The model breaks when mean |B| passes roughly 1e-4 (A between steps 8 and 15; B is degrading at step 60 with
  9.6e-5). After that the cheapest answer left is the class mix, which is the constant output seen in A2 and VA.
- It is not noise and not a bad direction: at lr 5e-7 the same direction lowers the training loss below P's
  (0.33 against 0.41 at step 60). My "mostly noise" wording in the working explanation was wrong.
- Fewer LoRA layers (D) does not prevent it. The clipped LoRA gradient is about 30 times the projector's.
- C failed on a script error (freezing the projector also froze the LoRA weights); fixed and rerun below.
By the rule: only B2 holds (training-probe loss 0.33 within 0.05 of P's 0.41; spread 0.24 >= half of 0.22).
So the ONE full run is B2: out/vlmB_lora_lowlr, 3 epochs from out/vlmB_s1b, projector lr 5e-5, LoRA lr 5e-7.
Written before it runs: over 722 steps the learning rates sum to about 2e-4, above the level where B degraded, so
this run may still degrade late; if it does, that is the result and a cap on total LoRA movement is the next
(post hoc) idea. The 31B fold queue of Amendment 20, started at 19:18 and 5 minutes into the Boone out-of-the-box
pass with nothing written, was stopped to let this 25-minute job go first, and restarts after it unchanged.

## Amendment 21 (2026-12-05 19:35, logged before any ViT-g run): does a larger DINOv2 help? Frozen ViT-g/14 probe

Requested by Justin, to run after everything already queued. ViT-L was the only DINOv2 size ever tried; no reason
for skipping ViT-g is recorded anywhere.
- Encoder: DINOv2 ViT-g/14 with registers (timm `vit_giant_patch14_reg4_dinov2.lvd142m`, about 1.1 billion
  parameters, 1,536-wide tokens), frozen. Everything else is the ViT-L recipe unchanged, through the existing
  scripts in experiments/ian_dino_layers with `BACKBONE=vg` (common.py, tokens.py and lp.py got a token-width
  constant; the default ViT-L path is unchanged; common.bak_1205.py is the copy from before).
- Arms: `lp_vg` (twin of lp, 0.612) and `lp_LB_vg` (twin of lp_LB, 0.636). Same 224 px grey crops, pooling over
  the outline, [before, after, change], logistic regression with C chosen inside each training fold,
  leave-one-area-out, 1,077 development houses.
- Comparison: each against its ViT-L twin, paired bootstrap of the 4-class macro-F1 difference (2,000, seed 662),
  plus per-class F1 (src/vitg_compare.py -> out/vitg_compare.txt).
- Not done: no fine-tuning of ViT-g, no Version B on ViT-g tokens. Not a DIRT arm; DIRT tokens are extracted with
  the rest (no labels involved) but nothing is scored on DIRT.
- Expectation written before the run: within about 0.02 of ViT-L either way, because the labels (34 major houses)
  are the limit, not the encoder.

Amendment 18 results (2026-12-05 19:45).
Variant C rerun (projector frozen, only LoRA moves, lr 5e-5): collapses on its own. Training-probe loss 0.32 at
step 0, 3.80 at step 15; from step 30 all 39 validation houses "no damage" (spread 0.003). So the LoRA updates
alone cause the collapse; the projector plays no part.
The one full run by the rule (out/vlmB_lora_lowlr: Version B from s1b, 3 epochs, projector lr 5e-5, LoRA lr 5e-7,
fold TFD, 282 held-out houses, scored once): NOT collapsed. Training accuracy 0.84-0.97 throughout (old LoRA run:
0.52-0.70). macro-F1 0.568 [0.507, 0.630]; predicts 154 none / 89 minor / 14 major / 25 destroyed.
  minus old LoRA run c_lora (0.392): +0.176 [+0.121, +0.237]
  minus no-LoRA run c_proj (0.554):  +0.014 [-0.042, +0.078]
  minus s1b start (0.570):           -0.001 [-0.064, +0.065]
AUC damaged vs intact 0.936 (c_proj 0.933); major vs minor 0.631 (c_proj 0.645).
Final mean |B| 4.4e-5, below the roughly 1e-4 level where the diagnosis runs broke; the late degradation I wrote
down as a risk before the run did not happen.
Reading: a LoRA learning rate 100 times lower than the projector's prevents the collapse. It does not make
Version B better: with LoRA it equals the projector-only model. One fold, one seed; other ways of limiting the step
(lower alpha, a cap on |B|, SGD) were not tested. Not tested on Version A (raw pixels), where both LoRA runs
collapsed at language-model LoRA lr 1e-4 and 2e-5.

## Amendment 22 (2026-12-05 21:50, logged before the comparison is computed): DINOv3 ViT-L next to the ViT-g probe
- User request: after the ViT-g probe, set the DINOv3 ViT-L model beside it. DINOv3 has no g size (S, S+, B, L, H+, 7B),
  so DINOv2 ViT-g/14 stays the "larger DINO" arm (Amendment 21).
- No new DINOv3 run: the frozen probes on DINOv3 ViT-L/16 SAT-493M already exist from 2026-11-29
  (`ian_dino_layers/out/lp_v3`, `out/lp_LB_v3`; Addendum 5 of that plan), same crops, folds, seed and C grid as the
  ViT-L and ViT-g probes. Saved 4-class macro-F1: lp_v3 0.628, lp_LB_v3 0.631 (DINOv2 ViT-L: 0.612, 0.636). These
  numbers were seen before this amendment; what is new is only the paired comparison.
- Comparison (`src/v3_compare.py`, run once after "VITG DONE"): paired bootstrap, 2,000 resamples, seed 662, of the
  4-class macro-F1 difference over the 1,077 development houses for lp_v3 - lp, lp_LB_v3 - lp_LB, lp_vg - lp_v3 and
  lp_LB_vg - lp_LB_v3. Descriptive, outside the Holm family; DIRT is not read.
- Not planned unless asked: fine-tuning ViT-g or DINOv3 again (the three DINOv3 fine-tuned arms of 2026-11-29 scored
  0.564-0.577 against 0.609-0.636 for DINOv2).

### Amendment 20 results (2026-12-05 23:05): Version C on all three areas (1,077 houses) — the LCSO fold fails
`src/report.py vlm31_0 vlm31_V`; queue finished 22:56 (Boone train 107 min, LCSO train 68 min; 42.8 GB peak).
| fold (held-out houses) | C out of the box | C trained | lp_LB | ft_ES |
|---|---|---|---|---|
| Boone (286) | 0.008 | 0.533 | 0.411 | 0.458 |
| LCSO (509)  | 0.051 | 0.184 | 0.623 | 0.596 |
| TFD (282)   | 0.065 | 0.683 | 0.652 | 0.671 |
| pooled (1,077) | 0.045 [0.036, 0.057] | 0.388 [0.353, 0.418] | 0.636 | 0.634 |
Trained, pooled: minus lp_LB -0.248 [-0.300, -0.198]; minus ft_ES -0.246 [-0.300, -0.194]; minus Version B s1b
(0.510 pooled) -0.122 [-0.169, -0.081]. AUC damaged vs intact 0.873 (lp_LB 0.954: -0.082 [-0.114, -0.050]; ft_ES
0.973: -0.100 [-0.130, -0.071]); out of the box 0.809. Pooled confusion (rows true none/minor/major/destroyed):
[[435,46,94,28],[151,79,98,24],[9,6,13,6],[20,3,27,38]].
Boone + TFD only (568 houses, computed 22:10 before LCSO finished): 0.663 vs lp_LB 0.623, +0.040 [-0.033, +0.116].
LCSO fold: confusion [[123,0,88,26],[88,0,88,24],[8,0,4,5],[20,0,24,11]]; "minor" is never predicted (mean
probability 0.037) and only 11 of 55 destroyed houses are found. Training log: the smallest training set of the
three (687 rows; Boone fold 1,069, TFD fold 963), validation of 28 houses; collapse check at step 100 was collapsed
(all 28 "destroyed", std <= 0.009), recovered partly by step 300 so the stop rule did not fire; "minor" was never
predicted at any check; logged gradient norms 14-93 before clipping at every 25-step print. Training loss still fell
to 0.24, so the model fitted Boone + TFD houses and did not transfer to LCSO.
Reading: the TFD result (0.683, tie with DINO) does not hold across areas. Version C trained is significantly below
lp_LB, ft_ES and Version B on the pooled score. Cause of the LCSO failure not established (unstable training on the
smaller set vs a real area shift); one seed. No rerun has been made; any rerun with a changed recipe is post hoc.

### Amendment 21 and 22 results (2026-12-05 23:15): frozen ViT-g probe, and DINOv3 ViT-L beside it
ViT-g queue ran 22:57-22:59 (tokens 1 min). `out/vitg_compare.txt`, `out/v3_compare.txt`. 1,077 development houses,
paired bootstrap 2,000, seed 662. AUC = damaged (major + destroyed) vs intact, minor left out (added post hoc at
the user's request for "two scores"; not in Amendment 21 / 22 as logged).
| frozen probe | 4-class macro-F1 | AUC damaged vs intact |
|---|---|---|
| DINOv2 ViT-L lp / lp_LB | 0.612 / 0.636 | 0.959 / 0.954 |
| DINOv3 ViT-L SAT lp_v3 / lp_LB_v3 | 0.628 / 0.631 | 0.957 / 0.962 |
| DINOv2 ViT-g lp_vg / lp_LB_vg | 0.622 / 0.637 | 0.969 / 0.969 |
macro-F1 differences: lp_vg - lp +0.010 [-0.018, +0.038]; lp_LB_vg - lp_LB +0.001 [-0.040, +0.039];
lp_v3 - lp +0.016 [-0.014, +0.045]; lp_LB_v3 - lp_LB -0.005 [-0.041, +0.033]; lp_vg - lp_v3 -0.006 [-0.041, +0.029];
lp_LB_vg - lp_LB_v3 +0.006 [-0.032, +0.043]. All include 0.
AUC differences: lp_vg - lp +0.010 [-0.002, +0.024]; lp_LB_vg - lp_LB +0.015 [+0.001, +0.030] (the only interval
excluding 0, post hoc, uncorrected); lp_v3 - lp -0.002 [-0.015, +0.011]; lp_LB_v3 - lp_LB +0.008 [-0.005, +0.022].
ViT-g per area (Boone / LCSO / TFD): lp_LB_vg 0.557 / 0.597 / 0.625 vs lp_LB 0.411 / 0.622 / 0.652; major F1 0.274 vs 0.271.
LP-FT pairs DINOv3 - DINOv2 (post hoc, existing 2026-11-29 predictions): ft_v3 - ft -0.032 [-0.077, +0.015];
ft_v3_LCXC - ft_S4_noEB -0.057 [-0.102, -0.015]; ft_v3_EBLC - ft_S4_noXC -0.072 [-0.121, -0.022]; AUC differences
-0.016, -0.011, -0.008, all intervals include 0. The 4-class loss is the "major" class (F1 0.035 / 0.043 / 0.000
against 0.230 / 0.295 / 0.364); with major and destroyed merged the pairs tie (3-class 0.711-0.718 vs 0.710-0.711).
Reading: neither a larger DINOv2 nor DINOv3 changes the frozen four-class score. ViT-g ranks damaged against intact
slightly better. Fine-tuned DINOv3 with the DINOv2 recipe is worse on four classes in two of three arms.

## Amendment 23 (2026-12-05 23:05, logged before any run): fine-tuned DINOv2 ViT-g/14 (LP-FT)

Requested by Justin after the Amendment 21 result (frozen ViT-g = ViT-L). Amendment 21 said "no fine-tuning of
ViT-g"; this adds it. Exploratory, development houses only; not a DIRT arm.
- Recipe: the ViT-L LP-FT recipe of ian_dino_layers/ft.py, unchanged except the encoder (`BACKBONE=vg`, timm
  `vit_giant_patch14_reg4_dinov2.lvd142m`): stage 1 linear head on frozen pooled [before, after, change] tokens
  (100 epochs), stage 2 whole model 10 epochs, backbone lr 1e-5 with layer decay 0.75, head lr 1e-4, wd 0.05,
  warmup 50, batch 8 buildings, bf16, seed 662, leave-one-area-out, fixed epochs (no early stopping).
  Code change: the head and aux layers read the token width from common.DIM instead of a fixed 1024 (ViT-L path
  unchanged; copy from before in ft.bak_1205b.py).
- Arms: `ft_vg` (twin of `ft`, 0.609) and `ft_ES_vg` (twin of the best fine-tuned arm `ft_ES`, 0.634: Sentinel-1
  VV+VH at insertion point E). Same layer decay 0.75 means ViT-g's 40 blocks reach lower rates in the early blocks
  than ViT-L's 24; kept as is (recipe unchanged), noted as a difference.
- Comparison: each against its ViT-L twin and against lp_LB (0.636): paired bootstrap of the 4-class macro-F1
  difference (2,000, seed 662), per-class and per-area F1, AUC damaged (major + destroyed) vs intact (none)
  (src/ftvg_compare.py -> out/ftvg_compare.txt).
- Expectation written before the run: within about 0.02 of the ViT-L twins, because fine-tuning ViT-L did not beat
  the frozen probe and the frozen ViT-g matched ViT-L. If ViT-g does not fit in memory at batch 8, batch 4 with the
  same learning rates is used and noted.

### Amendment 23 results (2026-12-06 01:02, recorded 2026-12-07): fine-tuned ViT-g (LP-FT)
`src/run_ftvg.sh` ran 23:06-01:02 at batch 8 (fits; ~123 s per epoch on Boone / TFD, 88 s on LCSO, ~3x ViT-L).
`out/ftvg_compare.txt`, 1,077 development houses, paired bootstrap 2,000, seed 662.
| arm | 4-class macro-F1 | ViT-L twin | diff [95% CI] |
|---|---|---|---|
| ft_vg | 0.628 | ft 0.609 | +0.019 [-0.025, +0.059] |
| ft_ES_vg | 0.625 | ft_ES 0.634 | -0.009 [-0.060, +0.043] |
Against lp_LB (0.636): ft_vg -0.008 [-0.058, +0.039], ft_ES_vg -0.011 [-0.065, +0.044].
AUC damaged vs intact (this script scores (major + destroyed) / all four classes, so lp_LB reads 0.951 here, 0.954 in
report.py): ft_vg 0.944 vs ft 0.960 (-0.017 [-0.036, +0.000]); ft_ES_vg 0.954 vs ft_ES 0.961 (-0.007 [-0.019, +0.005]).
Per area (Boone / LCSO / TFD): ft_vg 0.589 / 0.565 / 0.650 vs ft 0.523 / 0.607 / 0.599.
Reading: as written before the run, within about 0.02 of the ViT-L twins and every interval includes 0. Neither a
larger frozen nor a larger fine-tuned DINOv2 changes the four-class score; lp_LB (0.636) stays the best arm.

## Amendment 24 (2026-12-07 15:45, logged before any run): untrained Versions A and B on Boone and LCSO
Requested by Justin, to fill the "untrained, all areas" cells of the results table before the presentation. Only
inference, no training. Exactly the TFD procedure on the other two folds:
- Version A out of the box: `src/vlmA2.py score --fold fold_Boone|fold_LCSO --zero` -> out/vlm0_48/<fold>.
- Version B out of the box: `src/vlmB_zero.py` with the fold given as an argument (code change: the fold was fixed to
  fold_TFD; default unchanged), projector at its random starting weights, seed 662 -> out/vlmB_0/<fold>.
- Scored with `src/report.py vlm0_48 vlmB_0` (out/report.json backed up and restored). Pooled 1,077-house 4-class
  macro-F1 and damaged vs not damaged macro-F1 go into slides 10-11. Not a DIRT arm.
- Version A trained (projection only, A3) on Boone and LCSO is NOT run now: ~81 min training per fold. Stays "–".
- Cancelled by Justin at 15:47 before anything ran. No new outputs; the table keeps its "–" cells.
