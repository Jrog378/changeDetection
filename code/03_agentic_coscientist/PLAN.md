# Agentic discovery: a Gemma co-scientist that uses DINO and open data APIs (plan, 2026-11-29)

Status: **PLAN, fixed before any agent run.** GGS 662 Agentic GeoAI (paper due 2026-12-07). The aim is scientific
discovery, not workflow automation: the agent generates and tests hypotheses about **why satellite damage
classification fails**, and the paper reports what was learned plus an evaluation of the agent itself.

## Roles
- **Gemma 4 31B** (local, Ollama 0.40.19, `gemma4:31b`, vision + tool calling) = the co-scientist. Two prompts on
  the same model: **proposer** (observes, hypothesises, designs a test) and **critic** (scores and challenges).
- **DINO** = the instrument, not the agent: the trained damage models, their embeddings and change maps.
- **Open data APIs** = new evidence the images do not contain (elevation, surge, flood zones, map context).
- **Human (the student)** = scientific governance: approves every test before it runs, can veto any claim.

## The loop (one cycle)
1. OBSERVE: the agent gets the current model's errors (default `lp_LB`, the best frozen DINOv2 model, out-of-fold
   on Boone / LCSO / TFD) and may call tools.
2. HYPOTHESISE: one hypothesis about a group of errors, with (a) the mechanism, (b) a measurable variable, (c) a
   prediction, (d) the observation that would refute it.
3. CRITIQUE: the critic scores importance, falsifiability, feasibility, test-set safety (1-5 each) and either passes
   it or sends it back once with reasons.
4. DESIGN: the agent writes the test as a fixed spec (variable, how it is computed, the arm, the prediction and the
   refutation threshold). Code appends it to `hypotheses.jsonl` and this PLAN before anything runs.
5. HUMAN GATE: the student approves / edits / rejects (command line).
6. ACT: code runs the test (`screen`: frozen-LP leave-one-area-out with the new variable(s) at L, same folds,
   seed, C grid and group scaling as `ian_dino_layers/lp.py`; minutes on CPU).
7. EVALUATE: code computes the result and the paired bootstrap 95% CI vs the base model; the agent states
   supported / refuted / inconclusive against its own pre-stated threshold; code checks every number it quotes.
8. REVISE: the agent proposes the next hypothesis (or a revision) with the result in its context.

## Tools (Python functions the agent can call; all refuse DIRT)
DINO / model tools:
- `errors(cls=None)`: misclassified buildings, true vs predicted class, probabilities, area, building numbers.
- `clusters(k)`: k-means of the misclassified buildings in DINOv2 embedding space ([before, after, diff] pooled
  tokens), with each cluster's size, label mix and mean building numbers.
- `neighbours(id, n)`: nearest buildings in DINO embedding space with their labels and predictions.
- `view(ids)`: before / after crops (outline drawn) sent to Gemma as images.
- `change(id)`: the patch-feature change score of the building (frozen DINOv2 map, `ian_change`).
- `describe(var)`: distribution of a variable by true class and by error type.
Data API tools (public, no keys; only building coordinates are sent; results cached in `cache/`):
- `elevation(ids)`: USGS 3DEP Elevation Point Query Service, ground elevation (m) at the building centre.
- `high_water(ids)`: USGS STN Flood Event Viewer, Hurricane Ian high-water marks: nearest mark's height and
  distance, interpolated surge height; surge depth = surge height - ground elevation.
- `flood_zone(ids)`: FEMA National Flood Hazard Layer (ArcGIS REST), flood zone code at the building centre.
- `osm(ids, what)`: OpenStreetMap Overpass (or the local OSM layer): distance to coastline / canal, building tags.
Test tool:
- `screen(variables)`: as step 6.

## What the paper reports
- Scientific: each hypothesis, its test, the result with CI, the verdict; what the supported ones say about the
  failure modes (e.g. surge vs wind, roof vs surroundings) and what that means for satellite damage assessment.
- The agent: share of hypotheses that were testable as first proposed, passed by the critic, approved by the
  human, supported, refuted; prediction accuracy; number of quoted figures that failed the code check; human
  overrides and why.

## Limits and rules
- Gemma never labels buildings and never makes the damage call (in GeoAI-Descriptions it over-called "damage").
- DIRT stays sealed: no tool reads it, and no cycle's result touches it. Screening is exploratory (no
  multiple-testing claim across cycles); a supported hypothesis is confirmed only by a later pre-declared test.
- Budget: up to ~6 cycles. GPU (Gemma) only when no training job is running.

## H1 (pre-registered by the agent 2026-11-30 00:19, awaiting approval)
- Underestimation of major damage in small buildings
- Mechanism: Visual signatures of 'major' damage (e.g., partial roof collapse) are less distinct or occupy fewer pixels in smaller buildings, resulting in smaller shifts in the DINOv2 feature space that fail to reach the model's threshold for 'major' damage, causing them to be classified as 'minor' or 'none'.
- Variables: log_area_m2 = log_area_m2
- Prediction: f1_major increases by >= 0.05; refuted if: The F1 score for the 'major' class is not significantly higher for buildings with log_area_m2 above the median of the 'major' class compared to those below it.
- H1 rejected by Justin (00:40): variable already in the base model; refutation rule does not match the test; the critic missed both.

## Agent changes during the study (logged as they happen)
- 2026-11-30 00:05: Ollama context 8K -> 32K (H1 first attempt stalled at the 8K limit); replies capped at 4,096
  tokens / 15 min; max 3 image views (2 buildings each) per cycle; tool results truncated at 6,000 characters.
- 2026-11-30 01:10: JSON replies degenerated at the end of long image-heavy conversations (H1 retry 1, H2: two
  4,096-token runaway replies). Fix: the agent states each hypothesis / review / verdict in plain text inside the full
  conversation, then a short separate call converts that text to JSON (content copied, not changed). The hypothesis
  request now also reminds the agent that the base model already contains log_area_m2 and built_share (the reason
  H1 was rejected; it was already stated in the system prompt). H2's failed attempt produced no hypothesis.
- 2026-11-30 01:35: the short conversion call also ran away (H2 retry: 4,096 tokens of blank lines from Ollama's
  schema-constrained JSON mode). Fix: no constrained mode; the reply's JSON block is parsed and its fields checked
  (temperature 0, repeat penalty 1.1, 1,500-token cap); every plain-text draft is saved
  (transcripts/drafts_current.json and each H<n>_propose.json). H2's second attempt produced no hypothesis.
- 2026-11-30 01:25: H2 attempt 3 produced a hypothesis and a critic PASS (drafts saved in
  transcripts/H2_attempt3_drafts.json): "major damage is under-predicted further from the coast" (misclassified major
  median coast_m 208.6 vs correct 91.55; variable coast_m; f1_major increase >= 0.01). The run then crashed in
  validate(): the JSON gave `variables` as plain strings instead of {name, expr} objects. Not logged in
  hypotheses.jsonl. Fix pending (accept plain variable names). Agent work paused by Justin at 01:27.
- 2026-11-30 12:45: fix for the H2 attempt-3 crash: variables are accepted as plain names, {name, expr} objects or
  {name: expr} maps and converted to {name, expr} (form only, content unchanged). Agent resumed by Justin; H2 re-run
  from the start (attempt 4), since attempt 3 was never logged.

## H2 (pre-registered by the agent 2026-11-30 12:44, awaiting approval)
- Underestimation of major damage due to cloud cover in before-images
- Mechanism: The model relies on DINOv2 features of the building in both the 'before' and 'after' images, as well as the difference between them. When the 'before' image is obscured by clouds, the baseline features are corrupted, which prevents the model from accurately detecting the transition to 'major' damage, leading to an underestimation of the damage severity.
- Variables: cloud_bldg_before = cloud_bldg_before
- Prediction: f1_major increases by >= 0.01; refuted if: f1_major increase < 0.01
- 2026-11-30 13:05: H2 (attempt 4) "major damage missed because the before image is clouded" (cloud_bldg_before,
  f1_major +0.01): critic PASS 5/5/5/4/5; **rejected by Justin**: evidence was 2 cited examples (only 2 of 26 missed
  major buildings are clouded), lp_LBC already ran essentially this test before the agent (major F1 0.271 -> 0.239),
  and 0.01 is inside the noise. Second cycle in a row where the critic passed a test that was not new or could not
  answer the question. Agent change for H3 onward: (1) the "earlier cycles" context now lists the pre-agent arms
  (lp, lp_LB, lp_LC, lp_LR, lp_LBC, lp_LBCR, lp_PC, lp_PB) with macro-F1 / major F1 and the noise level, read from
  their report.json files; (2) the proposer must give the share of the error group that has the feature and set
  min_effect above the noise; (3) the critic must score evidence <= 2 for a few cited examples and feasibility <= 2
  for a threshold inside the noise or a refutation rule that does not match the test.

## H3 (pre-registered by the agent 2026-11-30 12:59, awaiting approval)
- Underestimation of major damage in inland buildings
- Mechanism: Storm surge intensity decreases with distance from the coast; the model likely biases its predictions toward minor damage for buildings located further inland where the prior probability of major damage is lower and visual cues of damage are less extreme.
- Variables: coast_m = coast_m
- Prediction: f1_major increases by >= 0.1; refuted if: f1_major increase is less than 0.10
- H3 result: f1_major 0.271 -> 0.263 (diff -0.009, 95% CI [-0.134, 0.122]); code verdict inconclusive; agent verdict refuted; unverified numbers none
- 2026-11-30 15:15: new variables for H4 onward: Sentinel-1 per-building backscatter (sar_dvv_48, sar_dvh_48,
  sar_dvv_121, sar_dvh_121, sar_vv_pre, sar_vh_pre; `ian_dino_layers/sar.py`); the proposer prompt now names and
  describes every non-image variable (3DEP, FEMA, OSM, Sentinel-1). The pre-agent arm list does not yet include the
  SAR arms (lp_LBS, lp_LS), so the agent is not told that S at the head hurt, nor the post hoc sign flip; this keeps
  the sign flip available for the agent to find on its own. USGS STN unavailable (403 even in a browser).

## H4 (pre-registered by the agent 2026-11-30 14:14, awaiting approval)
- Underestimation of major damage in buildings outside high-velocity flood zones
- Mechanism: Buildings in zone_VE are exposed to high-velocity wave action, which typically results in severe structural failures (e.g., total collapse of the first floor) that create high-contrast visual signatures in imagery. In contrast, major damage in other zones (e.g., zone_AE) is more likely to be caused by wind or slower-rising floodwaters, which may result in less visually distinct damage (e.g., roof failure or interior flooding) that the model misclassifies as minor or no damage.
- Variables: zone_VE = zone_VE
- Prediction: f1_major increases by >= 0.06; refuted if: f1_major does not increase by at least 0.06
- H4 result: f1_major 0.271 -> 0.319 (diff 0.048, 95% CI [-0.041, 0.156]); code verdict inconclusive; agent verdict refuted; unverified numbers none
- 2026-11-30 15:50 correction: the post hoc "sign flip" was mostly Boone's 7 damaged buildings (see layers PLAN Addendum 6 correction); if H5 reports a flip, compare it against that note.
- 2026-11-30 16:10: H5 attempt 1 crashed in the critic's JSON (LaTeX $\pm$ = invalid JSON escape) after the critic returned REVISE (first REVISE in the study; reason: min_effect 0.06 inside major-F1 noise). Fix: stray backslashes are escaped before parsing. H5 re-run from the start; attempt-1 drafts in transcripts/H5_attempt1_drafts.json.

## H5 (pre-registered by the agent 2026-11-30 14:25, awaiting approval)
- Underestimation of major damage due to lack of structural change signal
- Mechanism: Optical imagery (DINOv2) can fail to distinguish major structural damage from minor damage or debris, especially when the building's footprint remains intact but the internal structure is compromised. SAR VV backscatter change (sar_dvv_48) is highly sensitive to structural collapse and increased surface roughness caused by debris, providing a complementary signal that can identify major damage where optical cues are ambiguous.
- Variables: sar_dvv_48 = sar_dvv_48
- Prediction: f1_major increases by >= 0.15; refuted if: f1_major increase is <= 0.15
- H5 result: f1_major 0.271 -> 0.314 (diff 0.043, 95% CI [-0.076, 0.168]); code verdict inconclusive; agent verdict refuted; unverified numbers none
- 2026-11-30 19:50: the verdict / next-question call did not see the earlier cycles (only the proposer and critic did), which is why H3's next question re-proposed building size (H1) and H5's re-proposed the VE zone (H4). Fix: history_text() (earlier cycles + pre-agent arms) is now in the verdict prompt too. Within one call the context is 1-9K tokens of the 32K window, so this was not a context-window overflow.

## H6 (pre-registered by the agent 2026-11-30 15:59, awaiting approval)
- Underestimation of major damage in buildings with lower base flood elevations
- Mechanism: In areas with lower BFE, the storm surge is less likely to cause total structural collapse and more likely to cause "major" structural damage (e.g., ground floor failure) while leaving the roof intact. This "roof-intact" major damage is visually similar to "minor" damage from an overhead perspective, creating a blind spot for the model.
- Variables: bfe_ft = bfe_ft
- Prediction: f1_major increases by >= 0.13; refuted if: f1_major increase < 0.13
- 2026-11-30 22:55: H6 (first cycle with the permanent context) "major damage missed where BFE is lower" (bfe_ft,
  +0.13): critic PASS 5/5/5/5/5; **rejected by Justin**: near-duplicate of H4 (bfe_ft ~ zone_VE, Spearman 0.65;
  13 vs 11 ft = VE vs AE) and p = 0.077. Positive: the threshold matched the noise level given in the context file,
  and the next questions no longer repeat H1/H4. Lesson added to context/study.md (proxies count as repeats).
  Budget of ~6 cycles reached: H1-H6.
- 2026-11-30 23:40, **governance change by Justin:** "even if it's already in the model the only reason we should
  exclude it would be if it's significantly worse, since running its own checks adds confidence and understanding."
  New rule: a hypothesis is rejected only if its test would be invalid or harmful, not for repeating earlier work;
  repeats run as labelled replication tests. H1, H2, H6 re-opened (`agent.py reopen`) and run as replications. Note
  logged with H1: adding a variable already in the base model gives about 0 by construction (it replicates that the
  model already uses size, not whether size explains the misses).
- H1 result: f1_major 0.271 -> 0.271 (diff 0.0, 95% CI [0.0, 0.0]); code verdict refuted; agent verdict refuted; unverified numbers none
- H2 result: f1_major 0.271 -> 0.282 (diff 0.011, 95% CI [-0.094, 0.129]); code verdict inconclusive; agent verdict refuted; unverified numbers none
- H6 result: f1_major 0.271 -> 0.317 (diff 0.046, 95% CI [-0.023, 0.14]); code verdict inconclusive; agent verdict invalid; unverified numbers none
