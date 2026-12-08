# Gemma 4 31B (vision) as an out-of-the-box damage classifier (plan, 2026-11-30 23:10, before any run)

User request: "run a test on the Gemma VLM out of the box and see the results". This is an evaluation only; it is
separate from the co-scientist agent (where Gemma never labels buildings) and its labels feed nothing.
- Model: `gemma4:31b` via local Ollama, default weights, no fine-tuning, no examples (zero-shot). Deterministic
  decoding (temperature 0, seed 662), thinking off, reply cap 300 tokens, context 8K. No study context or agent prompt.
- Input per building: two images, before (Maxar 2022-01-21) and after (2022-09-30), 112 m x 112 m centred on the
  building at 0.5 m, up-sampled to 448 px, building outline drawn in yellow (the same rendering as the agent's view
  tool). Text: the four-level damage scale definitions (xBD / CRASAR joint damage scale), asked for one label and a
  one-sentence reason as JSON. One retry if the reply cannot be parsed; still unparseable = "unparsed" (counted wrong).
- Buildings: all 1,077 damage-labelled development buildings (Boone, LCSO, TFD); DIRT not used.
- Measures: 4-class macro-F1 (primary), per-class F1, confusion matrix, binary damaged (major / destroyed) vs intact
  accuracy on the GGS 662 task buildings; compared on the same buildings with lp_LB (out-of-fold), ft_ES and HOT
  (default and fair cut-off) by paired bootstrap (2,000, seed 662). Clouded-before subset reported separately.
- Expectation stated in advance: earlier GeoAI-Descriptions work found Gemma over-calls damage; a zero-shot VLM is
  expected to be well below the trained models on 4 classes, closer on destroyed vs intact.
