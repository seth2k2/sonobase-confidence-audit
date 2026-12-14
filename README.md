# SonoBase confidence audit

Code and results for the paper **"Do the confidence signals of an ultrasound foundation model flag clinical measurement errors? An audit against official reference values"** (manuscript under review).

Promptable segmentation models such as SonoBase return a confidence score with every outline. This study tests whether that confidence, and four other zero-cost signals, warn about errors in the clinical measurements taken from the outlines. Measurements are checked against official reference values:

| Dataset | Measurement | Cases | Reference |
|:---|:---|:---|:---|
| HC18 | Head circumference (mm), ellipse fit + Ramanujan perimeter | 201 test images (194 patient groups) | Value measured by a sonographer |
| EchoNet-Dynamic | Ejection fraction (%), method of discs on end-diastolic and end-systolic outlines | 1,177 videos never seen by SonoBase | Clinical EF from the dataset |

Three models are compared: SonoBase, MedSAM2 and SAM 2.1. CAMUS, BUS-BRA and FUGC are used only to check confidence against outline overlap, because they have no official measurements.

**Main result:** the models' confidence gave little warning of which measurements were wrong. Most of the useful warning came from the size of the measurement, which a one-line baseline, (1 − confidence) × measurement, captured as well as any signal.

## What is in this repository

| Path | Contents |
|:---|:---|
| `tools/run_experiments.py`, `model_loader.py`, `uncertainty_signals.py` | Model loading, prompts, simulated correction clicks and the zero-cost signals |
| `tools/prepare_datasets.py`, `validate_saus_dataset.py` | Convert HC18, BUS-BRA, FUGC and CAMUS to SonoBase's data layout and check the result |
| `tools/patch_export_iou.py` | Patch for the SonoBase code so it exports the model's predicted IoU (its confidence score) |
| `tools/run_hc18_ramanujan.py` | HC18 test run with Ramanujan head circumference |
| `tools/run_echonet_external.py` | EchoNet-Dynamic run on the videos absent from SonoBase's training manifest |
| `tools/analyze_hc18_level2.py`, `analyze_echonet_external.py` | Per-dataset analyses (EchoNet-Dynamic follows the locked plan in `results/validation/`) |
| `tools/make_paper_results.py` | Every table and data figure of the paper, from the saved runs |
| `tools/make_paper_examples.py`, `figure_helpers.py` | Example figures (Figs 2 and 3), checked against the saved runs |
| `tools/paths.py` | Where the code looks for data, checkpoints and the SonoBase code |
| `tests/` | Unit tests |
| `results/paper/` | Paper tables (CSV) and figures |
| `results/tables/` | Per-dataset summary tables |
| `results/validation/echonet_external_plan.md` | Analysis plan locked before the EchoNet-Dynamic run |
| `data/hc18/` | Per-image HC18 results of all three models, and HC18 pixel sizes and official HC |

### Not included, and why

- **EchoNet-Dynamic videos and per-video results.** The EchoNet-Dynamic research use agreement does not allow redistribution, so only aggregate results are shared. With your own copy of the data, `python -m tools.run_echonet_external --manifest-only` rebuilds the list of videos used and the reason each other video was excluded.
- **Images and masks** of any dataset. Download them from their original sources (below).
- **Model weights.** Download them from their official releases (below).

## Setup

Tested with Python 3.12, PyTorch 2.5.1 (CUDA 12.4) on one NVIDIA RTX 4060 Ti (16 GB), on Windows 11.

1. **SonoBase code.** Clone <https://github.com/AlfredQin/sonobase> and check out commit `b6b2ab0920a4c8c0a6ac2146a8f8deada09ac4f4`. Then apply the confidence-export patch:
   ```
   python tools/patch_export_iou.py --repo <SONOBASE_RESEARCH>/sonobase
   ```
2. **Python packages.** `pip install -r requirements.txt` (install the PyTorch build that matches your CUDA version first).
3. **Checkpoints** in `<SONOBASE_RESEARCH>/checkpoints/`:
   - `sonobase_hiera_b_conv_s_conv_t.pt` from <https://huggingface.co/AlfredQin/sonobase> (weights licensed CC BY-NC 4.0)
   - `MedSAM2_latest.pt` from the MedSAM2 release (<https://github.com/bowang-lab/MedSAM2>)
   - `sam2.1_hiera_base_plus.pt` from the SAM 2 release (<https://github.com/facebookresearch/sam2>)
4. **Data** in `<SONOBASE_RESEARCH>/downloads/`:
   - SonoCorpus manifest `sonocorpus-manifest-v1.0.zip`: <https://doi.org/10.5281/zenodo.22770825> (gives SonoBase's train/test splits and the list of videos it was trained on)
   - HC18: images and official values from <https://doi.org/10.5281/zenodo.1322001> (version used by SonoBase's splits) and the version-2 value file from <https://doi.org/10.5281/zenodo.1327317> (used only for patient grouping)
   - BUS-BRA, FUGC and CAMUS from their original providers (see the paper's references)
   - EchoNet-Dynamic from Stanford AIMI (<https://echonet.github.io/dynamic/>), placed anywhere and pointed to with `ECHONET_DIR`
5. **Tell the code where things are:**
   ```
   SONOBASE_RESEARCH=<folder with sonobase/, checkpoints/, downloads/ and work/>
   ECHONET_DIR=<EchoNet-Dynamic folder with FileList.csv, VolumeTracings.csv and Videos/>
   ```
   Without them, `tools/paths.py` looks for a folder named `sonobase_research` next to this repository.
6. **Convert and check the data:**
   ```
   python -m tools.prepare_datasets
   python -m tools.validate_saus_dataset --dataset-dir <SONOBASE_RESEARCH>/work/SaUS --annotation-dir <SONOBASE_RESEARCH>/work/SaUS_Annotation/38_pt_8_bm_7_ext_v2 --dataset HC18 --split test
   ```

## Reproducing the paper

Run from the repository root. Model runs need a GPU; everything after them uses only the saved per-case files.

```
# model runs; run_experiments covers all three models by default (--models to choose),
# the other two take one model at a time (--model sonobase | medsam2 | sam2_no_ft)
python -m tools.run_experiments --datasets HC18 CAMUS BUS-BRA FUGC --splits test   # test-set runs -> work/runs (Table 8)
python -m tools.run_experiments --datasets HC18 --splits test --mode corr_ablation  # HC18 correction runs -> work/corr_ablation
python -m tools.run_hc18_ramanujan --model sonobase                                # HC18 with Ramanujan HC (~5 min per model)
python -m tools.run_echonet_external --model sonobase                              # EchoNet-Dynamic (~25 min per model)

# analyses, tables and figures
python -m tools.analyze_hc18_level2
python -m tools.analyze_echonet_external
python -m tools.make_paper_results                   # Tables 3-6 and Figs 1, 4, 5 (bootstrap, ~20 min)
python -m tools.make_paper_results --model medsam2   # comparison models, then:
python -m tools.make_paper_results --model sam2_no_ft
python -m tools.make_paper_results --cross-model     # Table 7
python -m tools.make_paper_results --overlap-only    # Table 8
python -m tools.make_paper_results --ef-category     # EF category at the 40% and 50% cut-offs
python -m tools.make_paper_examples                  # Figs 2 and 3
python -m unittest discover -s tests -p "test_*.py"
```

`tools/analyze_echonet_external.py` writes `results/tables/echonet_per_video.csv`, which contains per-video EchoNet-Dynamic values; it is listed in `.gitignore` so it is not pushed by accident.

## Licence

- **Code:** MIT (see `LICENSE`). Parts are adapted from SonoBase (MIT); see `NOTICE`.
- **Results and derived data** in `results/` and `data/`: CC BY 4.0.
- **HC18 material:** the ultrasound images in `results/paper/figures/` (Figs 2 and 3, outlines added) and the pixel sizes and official values in `data/hc18/` come from HC18 (van den Heuvel et al., 2018, <https://doi.org/10.5281/zenodo.1327317>), CC BY 4.0.
- **Datasets and model weights** keep their own licences and terms of use. In particular, SonoBase's weights are CC BY-NC 4.0 and EchoNet-Dynamic is under the Stanford research use agreement.

## Citation

If you use this code, please cite the paper (citation details will be added on publication) and the datasets and models it builds on.
