# EchoNet-Dynamic external test: locked plan

Written 2026-11-19, before the full model run. Runner: `tools/run_echonet_external.py`, SHA-256 `d59d67553ce2ce8cae66a28afe48e6ecbf13d95c78f36aa5d56bcba51bf37e6f`.

## Data
- EchoNet-Dynamic (Stanford AIMI), 10,030 apical four-chamber videos with official EF, EDV and ESV (FileList.csv) and expert tracings at two frames (VolumeTracings.csv).
- Included: videos absent from every row of the SonoCorpus v1.0 manifest (never seen by SonoBase), with exactly two traced frames, whose reference outline fills into one solid region (one connected component, no holes, filled area at least 80% of the polygon area). This rule does not use the official EF.
- Result: 1,177 videos (158 official TEST, 839 TRAIN, 180 VAL). Excluded: 8,798 seen by SonoBase, 49 broken reference outlines, 6 without two traced frames.
- EchoNet gives no patient identifier; each video is treated as one cluster.

## Measurement chain
- Level 1: expert outline, built from the tracing chords exactly as in the EchoNet code.
- Level 2: LV volume by the monoplane method of discs (20 discs) in pixel units. No pixel size is available, so volumes are not compared in mL.
- Level 3: EF = (EDV - ESV) / EDV x 100, compared with the official EF.
- Floor: EF from the reference outline vs official EF on the 1,177 videos: median absolute difference 1.09 points, 95th percentile 3.53 points. Every AI result is reported next to this floor.

## Model run
- Prompts: point_center, point_uniform, box_exact, box_jitter10 on each traced frame. Correction: 3 clicks, ideal or noisy, with or without the previous outline (mask_input).
- Click noise: sigma = 1.5% of the shorter image side, without the 4-pixel minimum (about 1.7 px, roughly 2.5 mm on these frames).

## Primary analyses (no author-chosen error thresholds)
1. EF error: |AI EF - official EF| per video and prompt, with patient-cluster bootstrap 95% intervals, shown next to the floor.
2. Whether each signal tracks EF error: Spearman correlation and risk-coverage curves (average EF error among the most-confident videos as coverage falls), with the area under the curve compared with random ordering. Signals: native predicted IoU, multimask consensus, logit stability, boundary entropy, and the logit EF range (EF from ED at score > -1 and ES at score > +1, and the reverse).
3. Gross failures: videos where either frame's overlap with the reference is below 0.5; AUROC of each signal for detecting them.
4. Review rules at a 20% budget with 3 correction clicks: remaining EF error versus random review.

The guideline EF category cut-off (40% or below, reduced EF) is reported as a secondary analysis only.
