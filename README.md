# BMHCP

BMHCP refines a segmentation mask in **two rounds of four yes/no questions**. For each candidate site, it simulates how the mask would change if the answer were foreground or background.

**Manuscript** · *Multi-view query selection and history-weighted fusion for two-round interactive medical image segmentation* · Submitted for publication.

![BMHCP workflow. Compare views, simulate both answers and select four sites. Reweight the views after round one, repeat selection, then fuse the predictions.](assets/bmhcp-overview.svg)

All eight replies update the predictions. The final view weights use all eight replies in 2D and the four second-round replies in 3D.

This repository runs **simulated interactions**. The simulator reads answers from reference masks. You need labeled data even for the short example. Obtain the images, masks and any split files listed below separately. No datasets, checkpoints or individual reader responses are bundled.

[Quick start](#quick-start) · [2D training](#train-a-2d-model) · [Dataset inputs](#other-datasets-and-models) · [Joint evaluation](#joint-evaluation)

## Install

Use Linux x86-64, Python 3.11 or 3.12 and an NVIDIA driver compatible with the CUDA 12.4 wheels. Run the commands from the repository root in Bash.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The default device is CUDA. For a CPU diagnostic of the main pipeline, install matching CPU builds of PyTorch 2.6.0 and torchvision 0.21.0 in place of the CUDA builds and pass `--device cpu` to training and inference. QaTa-COV19 and MosMedData+ use a [separate preprocessing environment](#train-a-2d-model). Auxiliary training and H-P6 inference require CUDA. Only the B10 timing comparison also needs a CUDA toolkit with `nvcc` and a host C++ compiler.

## Quick start

This example checks the 3D pipeline without downloading pretrained weights. It trains for **one update** and evaluates **one target**. Use fresh output names for each run.

### Prepare ReXGroundingCT

Obtain the dataset under its access conditions. Set `REX_ROOT` to the directory containing `rex_main_dataset_v2.json`, `ct/` and `mask/`. The split builder expects the complete roster of 1,134 unique scan names. The limit below applies to inference only.

```bash
export REX_ROOT=/path/to/ReXGroundingCT
python prepare.py rex --root "$REX_ROOT" --output data/rex
```

The output contains `fit/`, `tune/` and `confirm/`. Pass their parent directory to `--data`.

### Train, infer and evaluate

```bash
python train.py full_g --data data/rex --seed 17 --max-steps 1 \
  --output runs/check.pt
python infer.py --data data/rex --dataset confirm --checkpoint runs/check.pt \
  --methods ESC BMHCP --limit 1 --save-maps --output runs/check
python evaluate.py runs/check/scores.json --output runs/check/summary.csv
```

Check the outputs before running a full experiment.

| Output under `runs/check/` | What to check |
| --- | --- |
| `scores.json` | One target, both methods and `partial: true` |
| `BMHCP/000000.npz` | Eight query positions and answers, plus probability maps at initialization and after four and eight replies |
| `summary.csv` | Accuracy and severe-drop rate for ESC and BMHCP |

Use the counts in `scores.json` for evaluation. The saved 3D maps use 8-bit probabilities for display. A single target checks the pipeline only. Its interval does not estimate cohort uncertainty.

## Reproduce a cohort

For the full ReXGroundingCT comparison, run the fixed training schedule for each seed and evaluate the same targets with single-view expected squared change (ESC) and BMHCP.

```bash
for seed in 17 43 71; do
  python train.py full_g --data data/rex --seed "$seed" --output "runs/rex-$seed.pt"
  python infer.py --data data/rex --dataset confirm --checkpoint "runs/rex-$seed.pt" \
    --methods ESC BMHCP --output "runs/rex-$seed"
done
python evaluate.py runs/rex-{17,43,71}/scores.json --output runs/rex.csv
```

`dev_g` trains on `fit` for development on `tune`. The final `full_g` model trains on both groups. Evaluate it on `confirm`. Use the same seed for every stage of a model.

## Train a 2D model

For QaTa-COV19, set `QATA_ROOT` to the directory with `img/` and `labelcol/`. Set `SHEETS` to the directory containing the ordered `Train_text.xlsx`, `Val_text.xlsx` and `Test_text.xlsx` files. The first column must have the header `Image` and list mask filenames beginning with `mask_`. You must supply these split files.

```bash
python3.8 -m venv .preprocess
.preprocess/bin/python -m pip install -r configs/requirements-preprocess.txt
.preprocess/bin/python prepare.py qata --root "$QATA_ROOT" --sheets "$SHEETS" --output data/q

python train.py q_strict --data data/q --seed 17 --output runs/q-base.pt
python train.py q_gs --data data/q --seed 17 --parent runs/q-base.pt --output runs/q.pt
python infer.py --data data/q --dataset qata --checkpoint runs/q.pt \
  --methods ESC BR TTA RO QO U-U BMHCP --output runs/q
python evaluate.py runs/q/scores.json --output runs/q.csv
```

The first stage uses torchvision ImageNet weights. For offline training, pass the matching backbone state dictionary with `--parent` to the first stage. The second stage trains the response model with the visual network frozen. Use the **second** checkpoint for interactive inference.

| Dataset | ResNet-50 stages | ConvNeXt-Tiny stages |
| --- | --- | --- |
| QaTa-COV19 | `q_strict` → `q_gs` | `q_r2cxs` → `q_r2gs` |
| MosMedData+ | `m_strict` → `m_gs` | `m_r2cxs` → `m_r2gs` |

## Other datasets and models

Use `python prepare.py DATASET --root PATH --output NEW_DIRECTORY` for each dataset. The preparation key and inference split can differ. The [training recipes](configs/training.json) define the model settings. For LIDC-IDRI and NLSTseg, prepare the input manifests and referenced files before running the command. See [the chest readers](datasets/chest.py) for the expected columns and coordinate order.

| Preparation key | Required local inputs | Training or checkpoint | Inference split |
| --- | --- | --- | --- |
| `mos` | Same layout as QaTa, with MosMedData+ filenames and split sheets | 2D stages above or SAM | `mos` |
| `lidc` | `images/{case_id}.nii.gz`, `nodules.csv`, `annotations.csv` and the referenced masks | `full_g` or `full_pg` | `lidc` |
| `nlst` | `segments.csv` with `patient`, `image` and `indices` columns, 77 scans and sorted flat voxel indices in XYZ C order | `full_g` | `nlst` |
| `lndb` | `ct/`, `masks/`, `trainNodules.csv` and `trainNodules_gt.csv` | `full_g` or `full_pg` | `lndb_full` |
| `kits` | 210 `case_*` directories with imaging and segmentation NIfTI files | `kits19` | `kits_test` |
| `amos` | `AMOS22/imagesTr/` and `AMOS22/labelsTr/` with 200 CT and 40 MRI scans | `amos_ct` for 3D CT and transfer, `amos_mri_indomain` for in-domain MRI | `amos_ct_test`, `amos_mri_all`, `amos_mri_test` |
| `bcnb` | `dataset-splitting/test_id.txt`, `tumor_regions/` and `tumor_regions_mask/` | SAM | `bcnb` |

For LIDC-IDRI, both CSVs use `case_id`, `nodule_id`, `series_uid` and `tracking_uid`. The nodule table also needs `patient_id` and `n_annotations`. The annotation table needs `annotation_idx` and `mask_path`. Keep all paths relative to the dataset root.

### Cross-reader evaluation

Train PairedNet on the prepared LIDC-IDRI data with the matching frozen ReX checkpoint. For the example below, prepare LIDC-IDRI into `data/lidc` and train the seed-17 ReX model first.

```bash
python train.py full_pg --data data/lidc --parent runs/rex-17.pt --seed 17 --output runs/paired.pt
python infer.py --data data/lidc --dataset lidc --checkpoint runs/paired.pt \
  --methods b4_raw b4_other BMHCP --output runs/paired
python evaluate.py runs/paired/scores.json --baseline b4_other --output runs/paired.csv
```

### Public SAM checkpoints

Use [SAM 2.1 Base Plus](https://github.com/facebookresearch/sam2) with `--adapter sam2` or [SAM-Med2D](https://github.com/OpenGVLab/SAM-Med2D) with `--adapter med2d`. Check out the revision listed in [requirements.txt](requirements.txt), install the upstream dependencies and add the checkout to `PYTHONPATH`. The [loader](inference/loading.py) checks the exact checkpoint digest. Both adapters support clean test runs on `amos_mri`, `bcnb` and `mos`.

```bash
python prepare.py amos --root "$AMOS_ROOT" --output data/amos
python infer.py --data data/amos --dataset amos_mri --adapter sam2 \
  --checkpoint "$SAM2_CHECKPOINT" --methods ESC BMHCP --limit 1 --output runs/sam-check
```

## Interpret the results

- **Accuracy** is foreground IoU in 2D and whole-target Dice in 3D. A severe drop means a loss of more than five percentage points from initialization.
- **Paired comparisons** use the same ordered targets for each method. Pass all seed files together. The default endpoint is eight replies. Use `--step 4` for the first round. The CSV reports differences from the chosen baseline in percentage points.
- **Robustness** uses `infer.py --condition clean`, `one`, `iid` or `blob`. Evaluate each condition separately.

## Joint evaluation

The 28 comparisons in Supplementary Data 1 cover QaTa-COV19 and four 3D chest cohorts. H-P6 replays BMHCP's eight queries and replies with a separately trained readout. Skip this section for ordinary ESC versus BMHCP runs.

<details>
<summary>Train the auxiliary models and compute the simultaneous 95% intervals</summary>

Use the full training schedules for seeds 17, 43 and 71. Prepare the five datasets in `data/q`, `data/rex`, `data/nlst`, `data/lidc` and `data/lndb`. Use the ReX checkpoints from [Reproduce a cohort](#reproduce-a-cohort). Repeat the two QaTa training stages for each seed and name the response checkpoints `runs/q-17.pt`, `runs/q-43.pt` and `runs/q-71.pt`.

The auxiliary stage checks for 3,362 strict QaTa training images and 1,502 ReX targets across `fit` and `tune`. Use the same parent file for training and inference. Each seed needs one 2D auxiliary directory and one 3D auxiliary directory shared by the four volume cohorts.

```bash
set -e
scores=()
for seed in 17 43 71; do
  for source in q rex; do
    python train.py auxiliary --data "data/$source" --seed "$seed" \
      --parent "runs/$source-$seed.pt" --output "runs/aux-$source-$seed"
  done
  for dataset in qata confirm nlst lidc lndb_full; do
    methods=(BMHCP U-U H-U U-W H-P6)
    if [[ "$dataset" == qata ]]; then
      source=q
      data=q
    else
      source=rex
      methods+=(A-U S-W)
      case "$dataset" in
        confirm) data=rex ;;
        lndb_full) data=lndb ;;
        *) data="$dataset" ;;
      esac
    fi
    out="runs/joint-$dataset-$seed"
    python infer.py --dataset "$dataset" --data "data/$data" \
      --checkpoint "runs/$source-$seed.pt" --auxiliary "runs/aux-$source-$seed" \
      --methods "${methods[@]}" --output "$out"
    scores+=("$out/scores.json")
  done
done
python evaluate.py --joint "${scores[@]}" --output runs/joint.csv
```

Use clean replies and full cohorts. Omit `--max-steps` and `--limit`. The 15 score files yield 4 comparisons in 2D and 6 in each 3D cohort. The CSV reports differences in percentage points and simultaneous intervals from 20,000 paired bootstrap draws.

</details>
