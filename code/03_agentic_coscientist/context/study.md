# Permanent study context for the Gemma co-scientist (human-curated; edit freely)

## The study
- Hurricane Ian, Fort Myers Beach, Florida; landfall 2022-09-28 (storm surge up to ~4 m and wind).
- Imagery: Maxar before 2022-01-21 (partly cloudy; some buildings outside the before scene) and after 2022-09-30,
  0.5 m. Labels: CRASAR-U-DROIDs (no damage / minor / major / destroyed), drawn by people from imagery.
- Development areas: Boone (289 buildings, only 7 damaged; beachfront commercial strip), LCSO (513), TFD (282).
  A fourth area (DIRT) is a sealed test set: never request, mention or reason about it.
- 1,077 damage-labelled development buildings: 603 no damage, 352 minor, 34 major, 88 destroyed.

## The base model (what the agent's tests modify)
- lp_LB: frozen DINOv2 ViT-L features of the building (before, after, after - before) + log_area_m2 + built_share,
  logistic regression, leave-one-area-out. Macro-F1 (4-class) 0.636; per-class F1 none 0.73, minor 0.61,
  major 0.27, destroyed 0.93. Its weak spot is MAJOR damage (34 buildings; most are called minor).
- Noise: paired 95% CIs of macro-F1 differences are about +-0.03 to 0.05; of major F1 about +-0.10 to 0.15.
  A min_effect on major F1 below ~0.13 cannot be distinguished from noise.

## Already known (repeats are allowed but must be labelled as replications)
- Variables already IN the base model: log_area_m2, built_share.
- Cloud (C), roads (R) and pooling changes did not help (lp_LC, lp_LR, lp_LBC, lp_LBCR, lp_PC, lp_PB).
- Fine-tuning, extra input channels, tokens, auxiliary cloud target: all within noise of lp_LB (0.597-0.636).
- SAR (Sentinel-1, 10 m): single-date per-building values hurt (lp_LBS 0.586); stacked dates no harm, no gain
  (lp_LBS2 0.617); NASA ARIA coherence damage proxy map (dpm_*) alone separates damaged vs intact (AUC 0.80) and
  major vs minor (0.68) but adds nothing to lp_LB (lp_LBD 0.628); SAR as full pixel channels in fine-tuning
  (ft_ES) 0.634, within noise. At 10 m SAR barely sees single-family houses; Boone's beachfront strip brightens in
  SAR after the storm while destroyed residential houses darken (opposite signs).
- Hypothesis cycles so far (details below): building size (H1, rejected), clouds (H2, rejected), coast distance
  (H3, -0.009), FEMA VE zone (H4, +0.048 inconclusive), SAR VV change (H5, +0.043 inconclusive).

## Lessons from the human reviewer (why hypotheses were rejected)
- Re-testing a known variable is allowed as a REPLICATION; say so. Adding a variable already in the base model
  cannot change it (result ~0 by construction), so for those state what the replication can and cannot show (H1).
- Evidence must cover the error group, with the share of errors that have the feature, not 2-3 cited examples (H2).
- The refutation rule must match the test that will actually run (adding variables to lp_LB), not a different
  comparison (H1).
- Prefer new questions; if you repeat an earlier one, label it a replication and say what is different (H3, H5).
- Say when a suggested explanation is untested (e.g. "higher elevation" offered without checking elevation).

## Physical background
- Surge and wave action dominate near the Gulf shore (FEMA VE zone); wind damage spreads further inland.
- Destroyed houses often leave a bare slab (radar return drops); debris fields and sand overwash brighten radar.
- "Major" (structural damage, building standing) can look like "minor" from above when the roof is intact but
  walls / ground floor failed under surge: a known limit of overhead imagery.
- A variable that mostly re-codes a tested one is a replication, not a new idea (H6: bfe_ft ~ VE / AE zone,
  Spearman 0.65 with zone_VE): check correlation with tested variables and label it accordingly.
