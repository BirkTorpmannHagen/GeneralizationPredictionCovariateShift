# Collecting PACS, ImageNet-Sketch and DomainNet (GPU machine)

Goal: more natural shifts for the accuracy-estimation benchmark. The current benchmark has 14
(dataset, architecture) blocks and 34 natural-shift folds, and every statistical comparison is limited by
that. This adds:

| Addition | New blocks | New natural folds | Training needed | Download |
|---|---|---|---|---|
| ImageNet-Sketch | 0 (joins the two ImageNet blocks) | 2 (one per architecture) | none | about 8 GB |
| PACS | 2 | 6 | 2 small fine-tunes | about 0.2 GB |
| DomainNet | 2 | 10 | 2 large fine-tunes | about 18 GB |

Do them in that order: Sketch is inference only, PACS is small, DomainNet is the expensive one.

Everything below follows the existing pipeline: a dataset builder in `datasets/`, a testbed in `testbeds/`,
detector features through `eval_detectors.collect_all`, and softmax/logit dumps through
`collect_softmax_stats.py`. Model on `datasets/officehome.py` + `testbeds/officehome.py` (trained datasets)
and `datasets/imagenet_shift_datasets.py` + `testbeds/imagenet_shift.py` (ImageNet).

## Rules that apply to all three

These are the things that have gone wrong before. Check each one.

1. **No underscore in a natural-shift fold name.** `_parse_shift_type_from_fold` treats everything before the
   first `_` as a synthetic shift family, so a fold called `art_painting` is read as a synthetic family `art`
   and silently dropped from the evaluation. Use `ArtPainting`, `Clipart`, `ImageNet-Sketch`, and so on.
2. **Fold names `train`, `ind_val`, `ind_test` are reserved** and must exist for every dataset.
3. **Seeded, deterministic splits.** Sort file lists before splitting and use a fixed seed
   (`train_test_split(..., random_state=42)` as in `datasets/officehome.py`). The NICO problem was an unseeded
   shuffle that put training images into `ind_val`.
4. **Each dataset item returns `(image, label, index)`**, with `index` stable across runs. The softmax dumps
   and the feature CSVs are joined on it.
5. **Unshuffled evaluation loaders.** `testbeds/base.py` already uses `shuffle=False`; do not override it.
6. **Same preprocessing as the other datasets:** `Resize((INPUT_SIZE, INPUT_SIZE))` + `ToTensor()`, no
   mean/std normalisation, for training and evaluation alike.
7. **Nine detectors, no Glow:** `DETECTORS_ALL_NO_GLOW` (`grad_magnitude, cross_entropy, entropy, energy, knn,
   msp, mahalanobis, react, vim`). Check that `entropy` is in the list you pass.
8. **Both architectures:** `resnet` (ResNet-101) and `vit` (ViT-B/16).
9. **Logits must be saved.** `collect_softmax_stats.py` writes `data/softmax/<model>/<dataset>/<fold>.npz`
   with `p`, `z`, `y`, `idx` (and projected features under `data/features/`). The temperature-scaled
   baselines (ATC, COT, COTT) are computed from `z`, so a dump without `z` is not usable.

## 1. ImageNet-Sketch (no training)

**Data.** 50,889 sketches, 1000 classes, folders named by wnid. Put it at
`../../Datasets/imagenet_shift/sketch/<wnid>/*.JPEG` (same root as `imagenet-r`). It is distributed from the
ImageNet-Sketch GitHub repository (Google Drive link) and as `imagenet_sketch` on Hugging Face; check the
current link, it is not in `scripts/download_uae_datasets.sh` yet.

**Code change.** In `datasets/imagenet_shift_datasets.py`, add the fold to the organic dict:

```python
ORGANIC = {"ImageNet-R": "imagenet-r", "ImageNet-A": "imagenet-a", "ImageNet-Sketch": "sketch"}
```

Labels are mapped through the wnid folder names by the existing code, so nothing else changes. ImageNet-A
stays collected; it is excluded at analysis time (`EXCLUDED_NATURAL_FOLDS`).

Optional, same effort: ImageNet-V2 (about 1.2 GB, already in the download script). Its folders are named by
class index `0`..`999`, not by wnid, so it needs its own mapping (`int(folder_name)` is the label). Name the
fold `ImageNet-V2`.

**Collect.** Only the organic folds are new, so only the `normal` mode has to be recollected (the synthetic
sweep is on `ind_test` and is unchanged):

```bash
python -c "from eval_detectors import *; collect_all(detectors=DETECTORS_ALL_NO_GLOW, datasets=['ImageNet'], models=['resnet','vit'], modes=['normal'], batch_size=32, overwrite=True)"
```

`collect_all` defaults to `TESTBEDS`, which does not contain ImageNet (it is in `IMAGENET_TESTBEDS`). If the
call above reports an unknown dataset, run it the way `run_imagenet_collect.sh` does.

Then the softmax dumps for the new fold. `collect_softmax_stats.collect` skips folds that are already in
`figures/softmax_stats.csv`, so it should only process `ImageNet-Sketch`; check its log to confirm it did not
skip the block entirely:

```bash
python -c "import collect_softmax_stats as c; c.collect(datasets=['ImageNet'])"
```

**Check.** `data/{resnet,vit}/feature_data/ImageNet_normal_msp.csv` has a fold `ImageNet-Sketch` with about
50,889 rows; `data/softmax/{resnet,vit}/ImageNet/ImageNet-Sketch.npz` exists and contains `z`. Expected
1000-way top-1 accuracy on Sketch is roughly 0.25–0.35 for these models under this preprocessing.

## 2. PACS (2 new blocks)

**Data.** About 10,000 images, 7 classes, 4 domains: `photo`, `art_painting`, `cartoon`, `sketch`. Put it at
`../../Datasets/PACS/<domain>/<class>/*.jpg` (the common "kfold" layout). Available on Hugging Face
(`flwrlabs/pacs`) and Kaggle; check the current link.

**Design.**
- In-distribution domain: `photo` (1,670 images). Stratified 80/10/10 split into `train` / `ind_val` /
  `ind_test`, seed 42, exactly as `datasets/officehome.py` does.
- Natural-shift folds: the three other domains, whole. **Name them `ArtPainting`, `Cartoon`, `Sketch`** (no
  underscore; see rule 1).
- Dataset name in file names and code: `PACS`.

**Code.**
1. `datasets/pacs.py`: copy `datasets/officehome.py`, set the in-distribution context to `photo`, and map the
   domain folder names to the fold names above when building the `oods` dict.
2. `testbeds/pacs.py`: copy `testbeds/officehome.py`; checkpoint path
   `classifier_logs/{model}/PACS/checkpoints/best.ckpt`; set `self.glow = None` (no flow model).
3. Register it: `testbeds/__init__.py`, `TESTBEDS` in `eval_detectors.py`, `CLASSIF` in
   `collect_softmax_stats.py`, `DATASETS` in `utils.py`.

**Train.** Same recipe as the other datasets (`classifier/train.py`: Adam 1e-3, cosine schedule with warm
restarts, flips and rotations, ImageNet initialisation), once per architecture. `train.py` selects datasets by
editing its `__main__` block and `model_type`; add a PACS line and run it for `resnet` and for `vit`. With
1,336 training images this takes minutes per epoch at most; the usual 300-epoch budget is fine but early
stopping on validation accuracy is enough.

**Collect.**

```bash
python -c "from eval_detectors import *; collect_all(detectors=DETECTORS_ALL_NO_GLOW, datasets=['PACS'], models=['resnet','vit'], batch_size=16, overwrite=True)"
python -c "import collect_softmax_stats as c; c.collect(datasets=['PACS'])"
```

The first call runs the nine synthetic families (20 intensities each) plus `normal`.

**Check.** In-distribution accuracy on `ind_val` should be above 0.9 for both models (photo is easy). If it is
not, fix training before collecting; a weak model makes the block close to useless. `ind_val` has only about
167 images, so thresholds are noisy; that is a known limitation of this block, not a bug.

## 3. DomainNet (2 new blocks)

**Data.** About 590,000 images, 345 classes, 6 domains. `bash scripts/download_uae_datasets.sh domainnet`
fetches the six zips into `../../Datasets/domainnet/<domain>/<class>/*`. Also download the official split
lists (`<domain>_train.txt`, `<domain>_test.txt`) from the DomainNet page. Use the cleaned versions of
`clipart` and `painting` if the script's source offers them.

**Design.**
- In-distribution domain: `real`. Use the official `real_train.txt` for training, hold out a stratified 10% of
  it (seed 42) as `ind_val`, and use the official `real_test.txt` as `ind_test`.
- Natural-shift folds: the official test lists of the other five domains, named `Clipart`, `Infograph`,
  `Painting`, `Quickdraw`, `Sketch`.
- Dataset name: `DomainNet`.
- Class indices must be the same across domains: build the class list once from the sorted class folder names
  of `real` and reuse it for every domain.

**Cost controls** (follow what the ImageNet block does):
- Synthetic sweep on a 5,000-image subset of `ind_test`, not the full test list: give `ind_test` a
  `shift_base` attribute and override `ood_loaders` as in `testbeds/imagenet_shift.py`.
- `ind_val`: cap at 5,000 images.
- The detectors' reference set (training features for kNN, Mahalanobis, ViM, ReAct) is already capped at
  50,000 by `FeatureSD.REFERENCE_CAP`.

**Train.** This is the expensive step: about 120,000 training images, two architectures. The standard
300-epoch budget is not realistic; use 30–40 epochs with the same optimiser and schedule, and note the epoch
count so it can be reported. Target in-distribution top-1 accuracy is roughly 0.75–0.80 for ResNet-101 and
0.80–0.85 for ViT-B/16 with ImageNet initialisation; clearly lower means something is wrong (check the label
mapping first).

**Code and collection.** Same three steps as PACS: `datasets/domainnet.py`, `testbeds/domainnet.py`,
registration in the four places, then

```bash
python -c "from eval_detectors import *; collect_all(detectors=DETECTORS_ALL_NO_GLOW, datasets=['DomainNet'], models=['resnet','vit'], batch_size=32, overwrite=True)"
python -c "import collect_softmax_stats as c; c.collect(datasets=['DomainNet'])"
```

`Quickdraw` test has about 52,000 images; the feature collection handles it, and the softmax dump keeps a
random 2,000 per fold as for every other dataset.

## Sanity checks before copying anything back

Run these for every new (dataset, model). They catch the failures seen in earlier collections.

```python
import numpy as np, pandas as pd
from utils import load_data
ds, model = "PACS", "resnet"                      # repeat for each
df = load_data(ds, "msp", batch_size=1, samples=1, model=model, shift="")
df = df[df.feature_name == "softmax"]
print(df.groupby("fold").correct_prediction.mean().filter(regex="^(?!.*_0)").round(3))   # accuracy per fold
iv = df[df.fold == "ind_val"]
print("corr(MSP, correct) on ind_val:", np.corrcoef(iv.feature, iv.correct_prediction)[0, 1])  # must be > 0.1
z = np.load(f"data/softmax/{model}/{ds}/ind_val.npz")
print(z.files, z["p"].shape)                      # must list 'z'
```

- Fold list contains `ind_val`, `ind_test`, every natural fold under its intended name, and
  `<family>_<intensity>` for nine families × 20 intensities.
- No natural fold name contains `_`.
- `corr(MSP, correct)` on `ind_val` is clearly positive. A value near 0 means scores and labels are mispaired.
- In-distribution accuracy is in the expected range, and accuracy on the natural folds is above chance.
- Accuracy from the softmax dump (`(p.argmax(1) == y).mean()`) matches the feature CSV accuracy for the same
  fold to within sampling noise.

## Copy back to the main machine

- `data/{resnet,vit}/feature_data/PACS_*.csv`, `DomainNet_*.csv`
- `data/{resnet,vit}/feature_data/ImageNet_normal_*.csv` (now with the `ImageNet-Sketch` fold)
- `data/softmax/{resnet,vit}/{PACS,DomainNet}/` and the new `data/softmax/{resnet,vit}/ImageNet/ImageNet-Sketch.npz`
- `data/features/{resnet,vit}/{PACS,DomainNet}/` and the new ImageNet file (projected features, for Dispersion)
- `figures/softmax_stats.csv` and `figures/softmax_stats_subsets.csv` (with the new rows)
- the changed code: `datasets/pacs.py`, `datasets/domainnet.py`, `testbeds/pacs.py`, `testbeds/domainnet.py`,
  `datasets/imagenet_shift_datasets.py`, and the registration edits
- the checkpoints are not needed on the main machine

## After copying back (main machine)

1. Add the datasets to the benchmark: `CLASSIFICATION` in `experiments/ranking_analysis.py` and `DATASETS` in
   `utils.py` (`"PACS"`, `"DomainNet"`).
2. Delete the caches so they are rebuilt with the new data:
   `figures/perfold_tables.pkl`, `figures/ts_baseline_stats.csv`, `figures/uae_synthetic_r2.csv`.
3. Rerun the analyses: `experiments.ranking_analysis`, `experiments.ts_baselines`, `experiments.label_shift`,
   `experiments.bayesian_test`, `experiments.bayesian_label_shift`, `experiments.detector_vs_uae`,
   `experiments.interchangeability`, `experiments.calibration_ablation`, `experiments.paper_figures`.

Expected benchmark afterwards: 18 blocks (9 datasets × 2 architectures) and 52 natural-shift folds
(34 + 2 Sketch + 6 PACS + 10 DomainNet), or 54 with ImageNet-V2.
