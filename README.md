[![Paper](https://img.shields.io/badge/Paper-PDF-9b2c2c?style=for-the-badge&logo=read.cv&logoColor=white)](https://arxiv.org/abs/2607.17581)

# Scalable Model-Assisted Multi-Target Estimation 📐

This repository implements the estimators from our UAI2026 [paper](https://proceedings.mlr.press/v337/hamilton26a.html).

Given a large dataset, multi-label AI model predictions, and a small
budget of human labels, these estimators produce **unbiased estimates of dataset-wide
totals together with statistically valid error bars**, for *many* targets
simultaneously (e.g. every semantic class in a segmentation dataset).

## 📖 Overview

The workflow is the same for every estimator:

1. An AI model predicts a per-unit measurement `g` for each unit (image), across every target (class).
2. Units are sampled for human labeling using importance sampling built from those predictions.
3. Human labels `f` are revealed for the sampled units.
4. An unbiased estimate of each target's dataset-wide total is formed and refined as more labels arrive.

Every estimate comes with a variance
estimate. We report the **95% confidence interval** as:

```
estimate  ±  1.96 * sqrt(var)
```

This repository includes:

- ✅ Four estimators (`estimators.py`)
- ✅ A ready-to-run Coralscapes example (`model/coral_counting.py`)
- ✅ A bring-your-own-data path via tensors (`model/tensor_counting.py`)
- ✅ A single command-line driver (`run.py`) that prints estimates and error bars

## 🔧 Installation

```bash
pip install -r requirements.txt
```

Only `numpy` and `torch` are needed for the estimators and for the bring-your-own-data
(`TensorCounting`) path. The remaining packages (`transformers`, `datasets`,
`torchvision`, `Pillow`, `tqdm`) are only required to build predictions for the
Coralscapes example.

## 📁 Repository Structure

```
├── estimators.py                 # The four estimators
├── run.py                        # CLI: run an estimator, print estimates + 95% CI
├── model/
│   ├── coral_counting.py         # Coralscapes dataset + SegFormer predictions
│   └── tensor_counting.py        # Your own data via saved f / g tensors
└── requirements.txt
```

## 📐 The Four Estimators

Each estimator treats **every class/channel as its own measurement target** and returns
per-target estimates in one pass.

| CLI name       | Class                        | What it does |
|----------------|------------------------------|--------------|
| `uniform_mc`   | `UniformMCEstimator`         | Uniform (simple random) sampling Monte Carlo estimate. Ignores model predictions, a simple baseline.|
| `uniform_diff` | `UniformDifferenceEstimator` | Uniform sampling on the residual `f - g`. A difference/offset estimator. Best when AI predictions are very accurate and labeling budget is small. |
| `ismix`        | `ISMixRegressionEstimator`   | Importance sampling with a squared-mixture proposal shared across all targets, plus a regression (control-variate) adjustment using model predictions. Performs well when sampling budget is sufficiently large (say >~10-20%) |
| `subset`       | `SubsetEstimator`            | Importance-sampling ratio estimator under Midzuno–Sen sampling (no regression). A robust default choice, scales well with a large number of targets. |

Each estimator's `.run()` returns `(outputs, counts, vars_list)`:

- `outputs[i]` — per-target estimates after `counts[i]` human labels
- `counts[i]`  — number of human labels used at iteration `i`
- `vars_list[i]` — per-target variance estimates (use `1.96 * sqrt(var)` for the 95% CI)

## 🚀 Running on Coralscapes

The Coralscapes model computes:

- `f` — ground-truth per-image, per-class pixel counts from the validation masks
- `g` — SegFormer (`EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024`) predicted per-class pixel counts

Run any of the four estimators and print estimates with error bars:

```bash
python run.py --dataset coral --estimator ismix
python run.py --dataset coral --estimator uniform_mc
python run.py --dataset coral --estimator uniform_diff
python run.py --dataset coral --estimator subset
```

Report estimates at a specific human-labeling budget (instead of the full run):

```bash
python run.py --dataset coral --estimator ismix --budget 200
```

Example output (one row per target / class):

```
Estimator: ismix   dataset: coral   labels used: 200 / 552

target          estimate     95% CI (+/-)     ground truth
------------------------------------------------------------
     0        1234567.00         45210.33       1230004.00
     1         889012.00         31877.10        901233.00
     ...
```

### First-run notes (caching & hardware)

- On first run, `CoralCounting` downloads the Coralscapes validation split and runs
  SegFormer inference. **This step calls `.cuda()`, so a CUDA GPU is required to
  build predictions from scratch.**
- Results are cached to `coral_gts.npy` (ground truth) and `coral_pred.npy`
  (predictions) in the working directory. If these files are present, no dataset
  download, model download, or GPU is needed — the estimators themselves run fine on CPU.

## 🧩 Using Your Own Dataset (`tensor_counting`)

To run the estimators on your own data, save two tensors (or NumPy arrays) of shape
`(N, num_targets)`, where `N` is the number of units and `num_targets` is the number
of measurement targets:

- **`f`** — ground-truth per-unit measurements (what a human label would reveal)
- **`g`** — your model's predicted per-unit measurements

```python
import torch

# f, g: shape (N, num_targets)
torch.save(f, "my_f.pt")   # ground truth
torch.save(g, "my_g.pt")   # model predictions
```

Then run any estimator:

```bash
python run.py --dataset tensor --estimator ismix --f_path my_f.pt --g_path my_g.pt
python run.py --dataset tensor --estimator subset --f_path my_f.pt --g_path my_g.pt --budget 100
```

`TensorCounting` automatically drops target columns that are entirely zero in `f`.

### Calling the estimators directly

If you prefer to work in Python rather than through `run.py`:

```python
import numpy as np
from model.tensor_counting import TensorCounting
from estimators import ISMixRegressionEstimator

model = TensorCounting("my_f.pt", "my_g.pt", seed=0)
est = ISMixRegressionEstimator(model)

outputs, counts, vars_list = est.run(seed=0)

# Final iteration: estimates and 95% confidence intervals per target.
estimates = np.asarray(outputs[-1])
ci        = 1.96 * np.sqrt(np.clip(np.asarray(vars_list[-1]), 0.0, None))

for t, (e, c) in enumerate(zip(estimates, ci)):
    print(f"target {t}: {e:.2f} ± {c:.2f}  (95% CI)")
```

The same pattern works for `UniformMCEstimator`, `UniformDifferenceEstimator`, and
`SubsetEstimator`.

## 📝 Notes

- These estimators are **without-replacement (WOR)** samplers.
- Variance estimates near the very start of a run (very few labels) may be `NaN` until
  enough samples are collected to fit the regression / ratio variance; the confidence
  interval becomes reliable once a modest number of labels have been drawn.
- Averaging estimates and coverage across several `--seed` values gives a more stable
  picture of estimator behavior.

## 📚 Citation

If you use this work, please cite:

```bibtex
@InProceedings{pmlr-v337-hamilton26a,
  title = 	 {Scalable Model-Assisted Multi-Target Estimation in Large Image Collections},
  author =       {Hamilton, Max and Lai, Jinlin and Sheldon, Daniel and Maji, Subhransu},
  booktitle = 	 {Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence},
  pages = 	 {1931--1946},
  year = 	 {2026},
  editor = 	 {Perković, Emilija and Malinsky, Daniel},
  volume = 	 {337},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {17--21 Aug},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v337/main/assets/hamilton26a/hamilton26a.pdf},
  url = 	 {https://proceedings.mlr.press/v337/hamilton26a.html},
  abstract = 	 {Computer vision models are increasingly used as measurement tools to estimate population-level quantities from large image collections, but prediction errors introduce bias and the resulting estimates lack statistical guarantees required in scientific applications. Prior work uses a Monte Carlo framework to combine model predictions with ground-truth annotations by sampling some images for humans to label and is able to provide unbiased estimates with controllable accuracy, but primarily addresses single-scalar estimation. We study the more general problem of multi-target estimation, where many quantities (e.g., class counts or proportions) must be estimated simultaneously, and adapt sampling and estimation strategies from survey sampling to this setting. Evaluations on five detection and segmentation datasets with 7–80 classes show that importance sampling excels with moderate annotation budgets or fewer targets, whereas uniform sampling with control variates is superior when estimating many targets or operating with minimal labels. Additionally, a subset-based ratio estimator remains highly competitive across all regimes. Ultimately, our framework effectively combines biased model predictions and limited human labels into rigorous scientific measurements.}
}
```
