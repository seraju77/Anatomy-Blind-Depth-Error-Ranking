<div align="center">

# Where does a frozen depth foundation model fail in endoscopy?

### Pixel-wise error ranking from anatomy-blind geometry and lighting cues

**Md Serajun Nabi** · **Marran Al Qwaid** · **Hezerul Bin Abdul Karim**

[![Manuscript](https://img.shields.io/badge/manuscript-under%20review-orange)](#citation)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org)
[![Backbone](https://img.shields.io/badge/backbone-Depth%20Anything%20V2%20Small%20(frozen)-6f42c1)](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--5729--7640-a6ce39?logo=orcid&logoColor=white)](https://orcid.org/0009-0000-5729-7640)

<img src="figures/method/overview.png" width="100%">

</div>

---

## Overview

Monocular depth foundation models are increasingly applied to endoscopy, but they do not say **which pixels of a depth map are unreliable**. This repository contains the code, notebooks, result tables and figures of a study that asks whether a small separate network can rank the pixel-wise errors of a **frozen** model, Depth Anything V2 Small, without retraining it and without a second depth pass.

* **Twelve anatomy-blind cues** are computed after one depth pass: 4 geometric cues of the predicted surface, 3 **virtual-light stimulus** cues and 5 photometric cues. None of them uses reference depth, organ labels or anatomy.
* A **local-cue head** (5×5 receptive field, 28,417 parameters, 0.51 ms per map) was selected during development; a **context-cue head** (dilated convolutions + image-wide summary, 40,737 parameters) was kept as a comparator.
* Heads were trained on **one synthetic colon source (UCL T1)** and tested on a same-source split (T3), on three **EndoSLAM Unity** organs and on **SimCol3D** colons II and III, which were never used for training, checkpointing or selection.
* Two hypotheses that the cue heads would **fail** on SimCol3D were written down before the first SimCol3D inference. **Both were refuted.**

| | Image-only head | Local-cue head (selected) | Context-cue head (comparator) |
|---|:---:|:---:|:---:|
| AUSE, SimCol II+III (18 sequences) ↓ | 0.378 | **0.328** | **0.280** |
| Paired Δ vs image-only [95% CI] | – | −0.052 [−0.057, −0.047] | −0.095 [−0.101, −0.089] |
| Sequences improved | – | 18 / 18 | 18 / 18 |
| p<sub>Holm</sub> (Wilcoxon) | – | 2×10⁻⁵ | 2×10⁻⁵ |

> **Scope.** The evidence supports better relative-error ranking on SimCol3D for **one backbone and synthetic images**. Differences on the three EndoSLAM Unity organs were not significant after multiple-testing correction, and neither cue head reduced aligned 3D point error at 80% retention. These negative findings are reported in full [below](#honest-reporting-and-limitations).

---

## Contents

- [Method](#method)
- [Datasets and roles](#datasets-and-roles)
- [Results](#results)
- [Honest reporting and limitations](#honest-reporting-and-limitations)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Citation](#citation)

---

## Method

<p align="center"><img src="figures/method/framework.png" width="100%"></p>
<p align="center"><sub><b>Framework.</b> Top: inference path. (a) Cue construction from one depth pass: the scale-free surface (<b>X</b>, <b>n</b>) gives the four geometric cues and feeds the virtual-light and photometric groups; the twelve maps are concatenated, resampled and standardised. (b) Local-cue and context-cue heads with channel widths. (c) Loss terms and training settings. Snowflake: frozen; flame: trained. Tiles are real outputs for one T3 frame.</sub></p>

### 1. Target error

The frozen model returns affine-invariant inverse depth $d$. For each frame, a scale $s$ and shift $t$ are fitted by least squares against the reference inverse depth $y$ on the valid pixels $\Omega$ (4-px border removed), and the target is the clipped log error:

$$
(s,t)=\arg\min_{s,t}\sum_{i\in\Omega}\left(s\;d_i+t-y_i\right)^2,\qquad q=s\;d+t,\qquad e_i=\min\left(\left|\log q_i-\log y_i\right|,\ 2\right).
$$

Reference depth is used only to build this training target and for evaluation. The head never receives it.

### 2. Anatomy-blind cues

**Scale-free surface.** Inverse depth is mapped to a robust depth

$$
z=B_9\left[\frac{1}{\mathrm{clip}\left(\frac{d-q_2}{q_{98}-q_2},0,1\right)+\sigma}\right],
$$

($q_p$: per-frame percentiles of $d$, $\sigma=0.263$ fitted on 100 training frames, $B_k$: $k\times k$ box mean), back-projected with a nominal pinhole ($f=0.5W$) to points $\mathbf X$, with normals $\mathbf n$ from central differences oriented towards the camera.

| Group | Cue | Definition (as in the code) | What it captures |
|---|---|---|---|
| **Geometric** | depth gradient | $\mathrm{clip}(20B_5[\lvert\nabla\tilde d\rvert],0,5)$ | depth discontinuities, silhouettes |
| | local relief | $\mathrm{clip}(3(\tilde d-B_{31}[\tilde d]),-5,5)$ | folds relative to the surroundings |
| | incidence cosine | $\mathbf n\cdot(-\hat{\mathbf X})$ | grazing view of the wall |
| | normal variation | $\mathrm{clip}(10B_5[\tfrac13\sum_j\lvert\nabla n_j\rvert],0,5)$ | surface curvature and noise |
| **Virtual-light stimulus** | $s_x,\ s_y,\ s_z$ | shading response of the predicted surface to a lamp moved by $\pm\varepsilon\mathbf e_k$ (below) | how the implied shading reacts to the geometry |
| **Photometric** | shading residual | $\rho=\mathrm{clip}(\log\frac{a}{\mathrm{med}\;a}-\log\frac{S_0}{\mathrm{med}\;S_0},\pm5)$, $a=\max(L^{2.2},10^{-4})$ | disagreement between image and predicted shading |
| | residual detail | $\mathrm{clip}(\rho-B_{31}[\rho],\pm5)$ | local part of that disagreement |
| | local contrast | $\mathrm{clip}(\mathrm{std}_9L/(\mu_9L+0.05),0,3)$ | texture and specular structure |
| | saturated, dark | $[L>0.95]$, $[L<0.08]$ | clipped highlights and shadows |

$\tilde d$: median/mean-absolute-deviation normalised inverse depth; $L$: Rec. 601 luminance.

<p align="center"><img src="figures/method/core_operators.png" width="100%"></p>
<p align="center"><sub><b>The two core cue operators.</b> (a) Virtual-light stimulus, repeated for each axis <i>k</i>: the predicted surface is shaded for a lamp at the camera and for lamps displaced by ±ε<b>e</b><sub>k</sub>, and the normalised responses are differenced. (b) Photometric agreement: frame luminance is compared with the predicted shading S<sub>0</sub> from (a). Output tiles are real maps for one T3 frame.</sub></p>

**Virtual-light stimulus.** A camera-mounted point light with inverse-square falloff gives the Lambertian shading of the predicted surface

$$
S(\boldsymbol\ell)_i=\frac{\max\left(\mathbf n_i\cdot\frac{\boldsymbol\ell-\mathbf X_i}{\lVert\boldsymbol\ell-\mathbf X_i\rVert},\;0.05\right)}{\lVert\boldsymbol\ell-\mathbf X_i\rVert^{2}},\qquad S_0=S(\mathbf 0).
$$

For each axis $k$ the lamp is displaced by $\pm\varepsilon\mathbf e_k$ with $\varepsilon=0.1\;\mathrm{med}\;z$, and

$$
R^{\pm}_k=\frac{S(\pm\varepsilon\mathbf e_k)}{S_0},\qquad r^{\pm}_k=\log\mathrm{clip}\left(\frac{R^{\pm}_k}{\mathrm{med}\;R^{\pm}_k},\tfrac13,3\right),\qquad s_k=\tfrac12\left(r^{+}_k-r^{-}_k\right),
$$

using $\lvert s_x\rvert$, $\lvert s_y\rvert$ (mirror-invariant) and signed $s_z$. To first order, $s_k$ is a directional derivative of log-shading with respect to the light position, so it depends on the local orientation and distance of the predicted surface, which is where a wrong depth gives an implausible shading response. It is computed analytically on the predicted surface: no image is rendered and the depth model is not run again.

### 3. Error-ranking heads

| Head | Layers | Receptive field | Params | ms / map (T4) |
|---|---|:---:|---:|---:|
| **Local-cue (selected)** | conv3×3 → GELU → conv3×3 → GELU → conv1×1 → GELU → conv1×1, width 48 | 5×5 | 28,417 | 0.51 |
| Context-cue (comparator) | 3 × [dilated conv3×3 (1, 2, 4) → GroupNorm → GELU] ⊕ image-wide mean → fusion block → conv1×1, width 32 | 17×17 + global | 40,737 | 0.94 |

Inputs are standardised with the channel mean and SD of up to 256 training frames. In the corrected inference, any channel whose training SD was below 0.01 (only the dark cue, which was constant in training) is switched off. The score $o$ ranks pixels within a frame: higher means larger expected error.

### 4. Objective and training

$$
\mathcal L=\mathrm{SmoothL1}\left(o,\;\log(e+0.01)\right)\;+\;\lambda\;\frac1P\sum_{(i,j)}\mathrm{softplus}\left(-(o_i-o_j)\;\mathrm{sgn}(e_i-e_j)\right),\qquad \lambda=0.5,\quad P=4096 .
$$

AdamW (lr 2×10⁻³, weight decay 10⁻², cosine decay), 20 epochs, 16 frames per batch, gradient clipping at 5, horizontal mirroring (p = 0.5), seeds 0, 1 and 2; the checkpoint with the lowest AUSE on every third T2 frame is kept. The depth model stays frozen throughout.

**Corrected inference**

```text
Input : frame x, frozen depth model f, trained head g, training statistics (mu, sd)
1  d     <- f(x)                                   # one depth pass (inverse depth)
2  X, n  <- surface(d)                             # scale-free points and normals
3  c_geo   <- geometric cues(d, X, n)              # 4 maps
4  c_stim  <- virtual-light stimulus(X, n)         # 3 maps, analytic, no re-rendering
5  c_photo <- photometric cues(x, S0)              # 5 maps
6  c     <- resample([c_geo, c_stim, c_photo]) to 112 x 112
7  sd[sd < 0.01] <- 1e9                            # switch off channels constant in training
8  o     <- g((c - mu) / sd)                       # per-pixel error score
Output: o, ranking the pixels of the frame from least to most reliable
```

---

## Datasets and roles

| Set | Source | Role | Frames used | Units for statistics |
|---|---|---|---:|---|
| T1 | UCL synthetic colon, texture 1 | training | 1395 | – |
| T2 | UCL, texture 2 | checkpoint selection | 588 | – |
| T3 | UCL, texture 3 | development, same-source test | 1395 | 15 sequences |
| Unity colon / small int. / stomach | EndoSLAM (VR-Caps), capsule view | development, cross-source test | 598 / 600 / 600 | 20 blocks each |
| **SimCol II + III** | SimCol3D | **held-out cross-source test** | – | 15 + 3 sequences |

SimCol3D was never used for training, checkpointing or head selection. Sources:
[UCL colonoscopy depth data](https://www.kaggle.com/datasets/mjshri23/colonoscopy-data-for-depth-prediction) ·
[EndoSLAM](https://data.mendeley.com/datasets/cd2rtzm23r/1) ·
[SimCol3D](https://doi.org/10.5522/04/24077763.v1) ·
[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf).
The datasets are not redistributed here; please obtain them from the providers under their licences.

---

## Results

Every number below is read directly from [`results/corrected_run/`](results/corrected_run). **AUSE** is the area under the sparsification error (lower is better), computed on 3000 seeded pixels per frame and averaged over frames, then over units. Paired statistics are unit-level: 10,000-sample percentile bootstrap CI, two-sided Wilcoxon signed-rank test, rank-biserial correlation $r_{rb}$ and Holm correction.

### Main result

| Method | T3 | Unity colon | Unity small int. | Unity stomach | SimCol II | SimCol III | SimCol II+III |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 0.536 | 0.569 | 0.556 | 0.532 | 0.546 | 0.536 | 0.543 |
| Intensity | 0.557 | 0.406 | 0.575 | 0.427 | 0.440 | 0.436 | 0.439 |
| Depth gradient | 0.633 | 0.583 | 0.550 | 0.434 | 0.672 | 0.616 | 0.653 |
| Flip-TTA spread | 0.509 | 0.524 | 0.501 | 0.462 | 0.522 | 0.499 | 0.514 |
| Appearance-TTA spread | 0.493 | 0.453 | 0.429 | 0.420 | 0.491 | 0.473 | 0.485 |
| Image-only head | 0.346 | 0.373 | 0.416 | 0.389 | 0.373 | 0.387 | 0.378 |
| Image-only local head | 0.394 | 0.391 | 0.379 | 0.376 | 0.388 | 0.427 | 0.401 |
| Flip-TTA head | 0.330 | 0.357 | 0.417 | 0.358 | 0.358 | 0.379 | 0.365 |
| Appearance-TTA head | 0.336 | 0.383 | 0.419 | 0.406 | 0.358 | 0.376 | 0.364 |
| **Local-cue head (selected)** | 0.298 | 0.367 | 0.397 | 0.383 | 0.320 | 0.344 | 0.328 |
| **Context-cue head (comparator)** | 0.211 | 0.357 | 0.391 | 0.352 | 0.280 | 0.281 | 0.280 |

### Paired statistics against the image-only head

Δ = AUSE(cue head) − AUSE(image-only); negative favours the cue head. **Bold**: significant after Holm correction. SimCol III alone has 3 sequences, so no test on it can reach significance.

| Set | Units | Local-cue Δ [95% CI] | r_rb | p_Holm | Context-cue Δ [95% CI] | r_rb | p_Holm |
|---|---:|---|---:|---:|---|---:|---:|
| T3 | 15 | **-0.047** [-0.056, -0.038] | -1.00 | <0.001 | **-0.134** [-0.144, -0.125] | -1.00 | <0.001 |
| Unity colon | 20 | -0.006 [-0.028, +0.017] | -0.19 | 1.000 | -0.016 [-0.040, +0.007] | -0.30 | 1.000 |
| Unity small int. | 20 | -0.019 [-0.034, -0.004] | -0.52 | 0.360 | -0.026 [-0.045, -0.006] | -0.56 | 0.266 |
| Unity stomach | 20 | -0.007 [-0.044, +0.030] | -0.08 | 1.000 | -0.038 [-0.076, +0.001] | -0.44 | 0.987 |
| SimCol II | 15 | **-0.053** [-0.059, -0.048] | -1.00 | <0.001 | **-0.093** [-0.100, -0.087] | -1.00 | <0.001 |
| SimCol III | 3 | -0.042 [-0.046, -0.039] | -1.00 | 1.000 | -0.106 [-0.113, -0.093] | -1.00 | 1.000 |
| SimCol II+III | 18 | **-0.052** [-0.057, -0.047] | -1.00 | <0.001 | **-0.095** [-0.101, -0.089] | -1.00 | <0.001 |

### Pre-specified hypotheses

| Hypothesis (stated before SimCol3D inference) | Δ AUSE [95% CI] | r_rb | p_Holm | Verdict |
|---|---|---:|---:|---|
| H1: context-cue head worse than image-only | -0.0954 [-0.1014, -0.0894] | -1.00 | 2e-05 | **refuted** |
| H2: local-cue head worse than image-only | -0.0515 [-0.0566, -0.0470] | -1.00 | 2e-05 | **refuted** |

<p align="center"><img src="figures/results/ranking_curves.png" width="95%"></p>
<p align="center"><sub><b>Sparsification curves</b>: remaining error as pixels are removed in score order, for all methods and the oracle.</sub></p>

<p align="center"><img src="figures/results/cross_dataset.png" width="95%"></p>
<p align="center"><sub><b>Unit-level comparison</b> across the evaluation sets.</sub></p>

### Which cues matter? Ablation of the local-cue head

| Set | No geometric | No stimulus | No photometric | Cues + image | No augmentation |
|---|---:|---:|---:|---:|---:|
| T3 | +0.030\* (+1.00) | +0.046\* (+1.00) | +0.046\* (+1.00) | -0.014\* (-1.00) | -0.009\* (-1.00) |
| Unity colon | -0.006 (-0.38) | +0.059\* (+1.00) | +0.062\* (+0.83) | +0.033\* (+0.94) | +0.008\* (+0.93) |
| Unity small int. | -0.001 (-0.13) | +0.043\* (+0.84) | +0.026\* (+0.76) | +0.005 (+0.24) | +0.005 (+0.45) |
| Unity stomach | +0.010 (+0.07) | +0.072\* (+0.90) | +0.031 (+0.32) | -0.026 (-0.55) | +0.012\* (+0.70) |
| SimCol II | -0.000 (-0.05) | +0.045\* (+1.00) | +0.048\* (+1.00) | -0.007\* (-0.98) | +0.001 (+0.12) |
| SimCol III | +0.010 (+1.00) | +0.034 (+1.00) | +0.051 (+1.00) | -0.010 (-1.00) | +0.013 (+1.00) |
| SimCol II+III | +0.002 (+0.24) | +0.043\* (+1.00) | +0.049\* (+1.00) | -0.008\* (-0.99) | +0.003 (+0.38) |

Cells: ΔAUSE of the variant minus the full head, with rank-biserial r_rb in parentheses; \* p_Holm < 0.05 within the five ablations of a set. For *Cues + image* a negative value means that adding the image channels helped.

Stimulus cues were significant on all six informative sets and photometric cues on most; geometric cues helped significantly only on the training source (T3).

<p align="center"><img src="figures/results/ablation.png" width="95%"></p>
<p align="center"><sub><b>Cue-group ablation</b> of the local-cue head with unit-level intervals.</sub></p>

<p align="center"><img src="figures/results/cue_analysis.png" width="95%"></p>
<p align="center"><sub><b>Cue analysis</b>: how each cue relates to error on each set, and how its distribution shifts relative to T3, with the empirical CDFs of all 12 cues.</sub></p>

### Secondary metrics, Friedman ranks and cost

<details>
<summary>Show Spearman, AUROC, Risk@80, Friedman test and run-time tables</summary>

#### Secondary metrics (frame averages)

**Spearman correlation (higher is better)**

| Method | T3 | Unity colon | Unity small int. | Unity stomach | SimCol II+III |
|---|---:|---:|---:|---:|---:|
| Image-only head | 0.290 | 0.254 | 0.203 | 0.225 | 0.229 |
| Appearance-TTA head | 0.308 | 0.243 | 0.182 | 0.200 | 0.258 |
| Local-cue head | 0.384 | 0.280 | 0.231 | 0.265 | 0.340 |
| Context-cue head | 0.573 | 0.264 | 0.207 | 0.301 | 0.434 |

**AUROC, worst 20% of pixels (higher is better)**

| Method | T3 | Unity colon | Unity small int. | Unity stomach | SimCol II+III |
|---|---:|---:|---:|---:|---:|
| Image-only head | 0.696 | 0.675 | 0.629 | 0.645 | 0.660 |
| Appearance-TTA head | 0.702 | 0.672 | 0.632 | 0.640 | 0.680 |
| Local-cue head | 0.742 | 0.679 | 0.646 | 0.646 | 0.710 |
| Context-cue head | 0.830 | 0.696 | 0.673 | 0.686 | 0.765 |

**Risk@80, remaining error after removing 20% (lower is better)**

| Method | T3 | Unity colon | Unity small int. | Unity stomach | SimCol II+III |
|---|---:|---:|---:|---:|---:|
| Image-only head | 0.889 | 0.872 | 0.882 | 0.903 | 0.893 |
| Appearance-TTA head | 0.888 | 0.869 | 0.885 | 0.901 | 0.881 |
| Local-cue head | 0.870 | 0.874 | 0.885 | 0.927 | 0.884 |
| Context-cue head | 0.817 | 0.847 | 0.851 | 0.895 | 0.852 |

#### Friedman test over all 16 methods (average rank, 1 = best)

| Set | Units | χ² | p | Image-only | Local-cue | Context-cue |
|---|---:|---:|---:|---:|---:|---:|
| T3 | 15 | 215.0 | 0.0e+00 | 8.60 | 4.07 | 1.00 |
| Unity colon | 20 | 189.7 | 0.0e+00 | 6.15 | 4.40 | 4.15 |
| Unity small int. | 20 | 179.8 | 0.0e+00 | 7.50 | 5.30 | 4.20 |
| Unity stomach | 20 | 85.5 | 0.0e+00 | 7.80 | 6.85 | 5.10 |
| SimCol II | 15 | 219.6 | 0.0e+00 | 9.67 | 4.00 | 1.00 |
| SimCol III | 3 | 44.8 | 1.0e-04 | 9.00 | 3.00 | 1.00 |
| SimCol II+III | 18 | 263.7 | 0.0e+00 | 9.56 | 3.83 | 1.00 |

#### Size and cost (head only, NVIDIA T4, batch 32, 112×112 maps)

| Method | Parameters | ms per map | Depth passes |
|---|---:|---:|---:|
| Local-cue head | 28,417 | 0.51 | 1 |
| Image-only head | 38,433 | 0.89 | 1 |
| Image-only local head | 24,961 | 0.37 | 1 |
| Flip-TTA head | 39,009 | 0.90 | 2 |
| Appearance-TTA head | 40,161 | 0.92 | 5 |
| Context-cue head | 40,737 | 0.94 | 1 |
</details>

### Downstream use: filtering 3D points

| Method | 100% | 90% | 80% | 70% | 50% |
|---|---:|---:|---:|---:|---:|
| Oracle (true error) | 0.713 | 0.453 | 0.352 | 0.286 | 0.189 |
| Image-only head | 0.713 | 0.529 | 0.457 | 0.425 | 0.369 |
| Appearance-TTA head | 0.713 | 0.515 | 0.444 | 0.411 | 0.351 |
| **Local-cue head (selected)** | 0.713 | 0.630 | 0.536 | 0.455 | 0.353 |
| **Context-cue head (comparator)** | 0.713 | 0.581 | 0.512 | 0.450 | 0.347 |

At 80% retention neither cue head reduced the aligned 3D point error relative to the image-only head, and the appearance-TTA head was lowest. Better ranking of relative error did not translate into better metric 3D filtering at this operating point.

<p align="center"><img src="figures/results/aligned_3d.png" width="95%"></p>

### Qualitative examples and training

<p align="center"><img src="figures/results/qualitative.png" width="95%"></p>
<p align="center"><sub><b>Qualitative examples</b>: frame, predicted depth, true error and the scores of the heads.</sub></p>

<p align="center"><img src="figures/results/training_curves.png" width="70%"></p>
<p align="center"><sub><b>Training loss and T2 validation AUSE</b>, mean over three seeds.</sub></p>

---

## Honest reporting and limitations

**Chronology** (all runs on 17 December 2026, UTC, from the notebook execution records).

1. **Development.** Heads were trained and the 5×5 field selected on T3 and the Unity organs. A stopping rule (beat every image-based and TTA method and the image-only head on at least three of the four development sets) was **not met**.
2. **First final run.** SimCol3D was tested anyway with frozen heads. Before any SimCol3D inference, H1 and H2 (cue heads worse than image-only) were written to a time-stamped file.
3. **Diagnosis.** The dark cue was constant in training, so its divisor was 10⁻⁴; the black corners of EndoSLAM frames then became about 10⁴ after standardisation and drove the heads far outside their training range.
4. **Corrected run.** Channels with training SD below 0.01 were switched off and field-of-view pixels excluded. **Weights were not changed.** T3 and SimCol3D values are identical in both runs, so H1 and H2 do not depend on the correction; the corrected Unity results are a post-hoc sensitivity analysis. First-run tables are in [`results/first_run/`](results/first_run).

**Limitations.** One backbone (Depth Anything V2 Small) · synthetic data only, all rendered in Unity · the EndoSLAM depth encoding is undocumented, so an informed assumption is used · Unity differences inconclusive · no gain for 3D filtering at 80% retention · an AUROC of about 0.77 is useful for prioritising pixels, not for accepting or rejecting individual ones.

---

## Repository structure

```text
.
├── anatomyblind/                   reusable implementation of the method
│   ├── cues.py                     scale-free surface, 12 cues, virtual-light stimulus
│   ├── heads.py                    LocalHead (selected), ContextHead (comparator), corrected inference
│   ├── training.py                 aligned log-error target, value + pairwise ranking loss, settings
│   └── metrics.py                  AUSE, Spearman, AUROC, Risk@80, bootstrap, Wilcoxon, r_rb, Holm
├── notebooks/                      the Kaggle notebooks that produced every number
│   ├── 1_development.ipynb         training, field selection, development evaluation
│   ├── 2_first_final_run.ipynb     first SimCol3D run with the pre-specified hypotheses
│   ├── 3_corrected_run.ipynb       corrected inference (all reported results)
│   └── S_supplementary_relighting_study.ipynb  supplementary study of an earlier re-lighting approach
├── results/
│   ├── corrected_run/              tables T0–T11 as CSV (reported results)
│   └── first_run/                  the same tables before the correction
├── figures/                        method and result figures used in this README
├── scripts/                        table and figure generation from the CSVs
├── examples/score_one_frame.py     score one frame with the frozen backbone and a head
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

The notebooks are the source of record. The `anatomyblind` package mirrors their code in a reusable form and keeps the same layer names, so state dicts saved by the notebooks load directly.

---

## Getting started

```bash
git clone https://github.com/seraju77/anatomy-blind-depth-error-ranking.git
cd anatomy-blind-depth-error-ranking
pip install -r requirements.txt
```

**Use the cues and heads in your own pipeline**

```python
import torch, torch.nn.functional as F
from anatomyblind import local_cues, LocalHead

img = torch.rand(1, 3, 364, 364)          # RGB frame in [0, 1]
d   = torch.rand(1, 364, 364) + 0.1       # inverse depth from your frozen depth model
c   = local_cues(img, d)                  # 1 x 12 x H x W anatomy-blind cues
head = LocalHead(cin=12, arch="rf5")      # 28,417 parameters
score = head(F.interpolate(c, (112, 112), mode="bilinear"))   # 1 x 112 x 112 error score
```

**Score a real frame with Depth Anything V2 Small**

```bash
python examples/score_one_frame.py frame.png --head local --weights local_head.pt
```

**Reproduce the study.** Run the notebooks in order on Kaggle with one GPU and the datasets attached as inputs: `1_development` → `2_first_final_run` → `3_corrected_run`. Each writes its CSV tables, and `scripts/` turns them into the tables and figures.

> Trained weights (`frozen_heads.pt`) are produced by `1_development.ipynb` and are not included in this repository.

---

## Citation

The manuscript is under review. If you use this code, please cite:

```bibtex
@misc{nabi2026anatomyblind,
  title  = {Predicting where a frozen monocular depth foundation model fails in endoscopy:
            pixel-wise error ranking from anatomy-blind geometry and lighting cues},
  author = {Nabi, Md Serajun and Al Qwaid, Marran and Karim, Hezerul Bin Abdul},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/seraju77/anatomy-blind-depth-error-ranking}
}
```

Corresponding author: Hezerul Bin Abdul Karim (hezerul@mmu.edu.my).

## Acknowledgements

Depth Anything V2, and the providers of the UCL synthetic colonoscopy data, EndoSLAM / VR-Caps and SimCol3D.

## License

The code is released under the [MIT License](LICENSE). The datasets and the Depth Anything V2 weights remain under their own licences.
