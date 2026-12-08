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


## Cycle record (generated)
H1 [tested] Underestimation of major damage in small buildings (metric f1_major increase) -> diff 0.0 CI [0.0, 0.0], code verdict refuted; human: Re-opened by Justin as a replication (policy 2026-11-30). Note: log_area_m2 is already in lp_LB, so ~0 is expected by construction.
H2 [tested] Underestimation of major damage due to cloud cover in before-images (metric f1_major increase) -> diff 0.011 CI [-0.094, 0.129], code verdict inconclusive; human: Re-opened by Justin as a replication of lp_LBC (cloud) with the agent's single variable cloud_bldg_before.
H3 [tested] Underestimation of major damage in inland buildings (metric f1_major increase) -> diff -0.009 CI [-0.134, 0.122], code verdict inconclusive; human: Approved by Justin 13:20
H4 [tested] Underestimation of major damage in buildings outside high-velocity flood zones (metric f1_major increase) -> diff 0.048 CI [-0.041, 0.156], code verdict inconclusive; human: Approved by Justin with a note: evidence not significant (4/8 correct vs 7/26 missed major buildings in VE, Fisher p = 0.39) and +0.06 is inside major-F1 noise (H3 paired CI +-0.13); a null is the likely outcome.
H5 [tested] Underestimation of major damage due to lack of structural change signal (metric f1_major increase) -> diff 0.043 CI [-0.076, 0.168], code verdict inconclusive; human: Approved by Justin with a note: medians differ but distributions overlap (major vs minor AUC 0.55, p = 0.30; missed major vs correct minor p = 0.38); in LCSO major < minor (0.45 vs 0.51 dB); sar_dvv_48 was one of the 6 SAR values in lp_LBS (which lowered macro-F1), not told to the agent by design.
H6 [approved] Underestimation of major damage in buildings with lower base flood elevations (metric f1_major increase); human: Re-opened by Justin as a replication / continuous version of H4 (BFE ~ VE zone).

Already tested before the agent (frozen DINOv2 LP, same folds; macro-F1 4-class / major F1; noise: paired 95% CIs of macro-F1 differences are about +-0.03 to 0.05, of major F1 wider):
- lp: extra none -> 0.612 / 0.227
- lp_LB: extra ['log_area_m2', 'built_share'] -> 0.636 / 0.271
- lp_LC: extra ['cloud_bldg_before', 'cloud_crop_before', 'cloud_bldg_after', 'cloud_crop_after'] -> 0.607 / 0.220
- lp_LR: extra ['log1p_road_m', 'log1p_main_road_m'] -> 0.613 / 0.190
- lp_LBC: extra ['log_area_m2', 'built_share', 'cloud_bldg_before', 'cloud_crop_before', 'cloud_bldg_after', 'cloud_crop_after'] -> 0.611 / 0.239
- lp_LBCR: extra ['log_area_m2', 'built_share', 'cloud_bldg_before', 'cloud_crop_before', 'cloud_bldg_after', 'cloud_crop_after', 'log1p_road_m', 'log1p_main_road_m'] -> 0.609 / 0.212
- lp_PC: extra none, pooling C -> 0.618 / 0.230
- lp_PB: extra none, pooling B -> 0.496 / 0.147
- lp_LBS: extra ['log_area_m2', 'built_share', 'sar_dvv_48', 'sar_dvh_48', 'sar_dvv_121', 'sar_dvh_121', 'sar_vv_pre', 'sar_vh_pre'] -> 0.586 / 0.176
- lp_LS: extra ['sar_dvv_48', 'sar_dvh_48', 'sar_dvv_121', 'sar_dvh_121', 'sar_vv_pre', 'sar_vh_pre'] -> 0.573 / 0.133
- lp_Sonly: extra ['sar_dvv_48', 'sar_dvh_48', 'sar_dvv_121', 'sar_dvh_121', 'sar_vv_pre', 'sar_vh_pre'] -> 0.254 / 0.034
- lp_LBS2: extra ['log_area_m2', 'built_share', 'sar2_dvh', 'sar2_dvv'] -> 0.617 / 0.222
- lp_LBS2_noscale: extra ['log_area_m2', 'built_share', 'sar2_dvh', 'sar2_dvv'] -> 0.612 / 0.233
- lp_LBSG: extra ['log_area_m2', 'built_share', 'sar2_dvh_gated', 'sar2_dvv_gated', 'optical_before_missing'] -> 0.614 / 0.229
- lp_LBD: extra ['log_area_m2', 'built_share', 'dpm_mean', 'dpm_max', 'dpm_frac'] -> 0.628 / 0.271