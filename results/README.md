# Results files

Small result files behind every number in the paper. No sealed DIRT outputs are included.
Four-class macro-F1 below is recomputed from these files (argmax of `probs.json` against the CRASAR labels).

## Gemma versions (`gemma_vlm/`)
Each `probs.json` maps a house index to probabilities for [no damage, minor, major, destroyed]. `fold_X` = trained on the
other two areas, predicted on area X.

| Folder | What it is | Boone | LCSO | TFD | Pooled |
|---|---|---|---|---|---|
| `vlm0_48` | Version A, untrained | – | – | 0.047 | – |
| `vlmA3` | **Version A, trained (paper)** | – | – | 0.235 | – |
| `vlmB_0` | Version B, untrained | – | – | 0.047 | – |
| `vlmB_s1b` | **Version B, trained (paper)** | 0.404 | 0.443 | 0.570 | 0.510 |
| `vlm31_0` | Version C, untrained | 0.008 | 0.051 | 0.065 | – |
| `vlm31_V` | **Version C, trained (paper)** | 0.533 | 0.184 | 0.683 | 0.388 |

Earlier runs kept for the record (see `code/02_gemma_vlm_versions_ABC/PLAN.md` for why each was replaced):
`vlmA`, `vlmA2`, `vlmA_rescored` (Version A runs that collapsed to the class prior, 0.159), `vlmB`, `vlmB_c_lora`,
`vlmB_c_proj`, `vlmB_lora_lowlr`, `vlmB_s2` (earlier Version B settings).
Text summaries: `vitg_compare.txt` (ViT-g vs ViT-L), `ftvg_compare.txt`, `v3_compare.txt`, `morning_*.txt`.

## DINOv2 + linear classifier (`dinov2_classifier/<arm>/report.json`)
Per-arm pooled and per-area scores, confusion matrices and chosen regularisation. Paper arms: `lp_LB` (ViT-L, frozen,
with building numbers: 0.636 pooled), `lp_LB_vg` (ViT-g: 0.637), `ft_ES` (LP-FT with SAR). Arm letters are defined in
`code/01_dinov2_damage_classifier/PLAN.md`.

## Cloud model (`cloud_hrc/`)
`joint_test.json`: HRC_WHU test-set cloud IoU for every arm (DINOv2 `dec_ft` 0.922; MSCFF reference 0.903).

## Agent (`agent/`)
Per-hypothesis outputs from the co-scientist runs. Hypotheses, critic scores and verdicts:
`code/03_agentic_coscientist/hypotheses.jsonl`; full conversations: `code/03_agentic_coscientist/transcripts/`.
