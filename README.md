# Topology of Grokking

## Six analysis graphs

Generate diagnostic plots from saved offline exports without retraining:

```powershell
python -m grokking.analysis_graphs --topology-dir outputs/topology_pilot_analysis --fourier-dir outputs/fourier_analysis --intervention-dir outputs/experiment01_22026311/sweep --output-dir outputs/six_graphs
```

Supply any subset of the three input directories and use a fresh output directory.
The topology input is the output of `grokking.study_analysis`; the Fourier input is
the output of `grokking.fourier_study`; the intervention input contains the sweep's
`results.json`. These can describe different runs and are plotted separately.
`graphs.json` records source paths and which graphs were generated or lack data.
Use `--representation mlp_activation` to inspect the MLP instead of the default
`post_block_residual`, and `--split train` for training intervention results.

The plots show (1) accuracy and loss, (2) raw/normalized H1 persistence alongside
activation RMS and held-out accuracy, (3) normalized H1 Betti heatmaps, (4) covariance
spectra at the first/middle/last checkpoints and effective rank over time,
(5) non-DC Fourier energy by fixed conjugate orbit alongside accuracy, and
(6) intervention dose–response curves for accuracy and loss at each checkpoint.
Behavioral event markers use each analysis's saved thresholds. Heatmaps preserve
irregular checkpoint spacing; invalid topology measurements appear blank.
Fourier orbit identities are exported to CSV. Control shading shows the range
across perturbation draws, not uncertainty across independently trained models.

The controlled modular-addition topology study now has a separate entry point:
`python -m grokking.study train`. See [methods, audit, validation, and exact commands](research/TOPOLOGY_STUDY.md).
It uses fixed splits/probes, resumable optimizer-step checkpoints and offline raw/RMS-normalized
H0/H1 analysis via `python -m grokking.study_analysis`. The historical paths below are preserved.
The initial smoke validation has since been followed by the exploratory pilot summarized below.

## Preliminary findings: cluster interventions

These are exploratory results from one modular-addition baseline training seed, not
replicated evidence that clustering causes grokking. The baseline uses modulus 113,
a 30% training split, and eight training-fitted Euclidean k-means clusters at the final
residual representation before the prediction readout. See the
[experiment 1 protocol](research/EXPERIMENT_01.md) for the intervention and controls.

The baseline exhibited delayed generalization: training accuracy reached sustained
99% by update 150, while held-out accuracy remained below 50% through update 2,200.
Held-out accuracy reached sustained 50%, 95%, and 99% at updates 2,250, 2,850, and
3,050, respectively. Thus the 50%–95% transition took approximately 600 updates,
with 2,700 updates between memorization and the 95% threshold. Here, “sustained”
requires five consecutive qualifying evaluations, recorded every 50 updates.

| Experiment | Preliminary observation | Interpretation |
|---|---|---|
| 1: reduce cluster separation | At update 4,000, full-strength contraction reduced held-out accuracy from 100% to 5.18%; matched random controls averaged 99.81%. Quarter-strength contraction retained 100%. | Strong disruption of the targeted directions damages the learned predictions more than matched random changes. |
| 2: separate or tighten clusters | At update 4,000, full-strength separation retained 99.24% accuracy, while full-strength tightening reduced it to 6.94%. Quarter-strength versions both retained 100%. At update 2,000, mild separation/tightening improved accuracy only modestly, from 39.28% to 40.59%/40.65%. | Increasing separation or compactness does not establish sufficiency for generalization. Tightening can remove useful variation within clusters. |
| 3: temporary intervention during training | For a strength-0.5 intervention over updates 1,000–2,000, the targeted and clean accuracy curves remained close and eventually approached 100%. | This tested intervention did not visibly produce a large shift in generalization timing. |
| 4: inverse-perturbation rescue | Reversing the perturbations restored loss to within approximately 3.25 × 10⁻⁸ of clean loss across the measured conditions. | This verifies numerical recovery under the inverse operation; it is an implementation control, not independent evidence about learning. |

Absolute accuracy and cross-entropy loss should be inspected together. An intervention
can beat matched controls on loss while still substantially reducing accuracy; a negative
excess loss alone does not demonstrate improvement over the untouched model.

The saved clustering diagnostic is the **between-cluster variance fraction**, measured
using the original assignments after intervention. It describes separation, not an overlap
percentage, and does not detect newly formed clusters. Silhouette scores and direct overlap
measurements have not yet been computed. Control draws measure perturbation variability;
they are not independent model training seeds. The offline intervention sweeps sample every
1,000 updates, too coarsely to resolve the 600-update transition in detail.

Local result directories (ignored by Git and therefore not included in a fresh clone):

- Experiment 1: `outputs/experiment01_22026311/sweep/` (`report.md`, `contrasts.csv`, `sweep_heldout.png`).
- Experiment 2: `outputs/experiment02_22027657/{separate,tighten}/` (reports, contrasts, and held-out plots).
- Experiment 3: `outputs/experiment03_22041274/` (`timing_heldout.png`, `timing_onset.png`, and branch histories).
- Experiment 4: `outputs/experiment04_22043007/` (`report.md`, `results.json`, `rescue_heldout.png`).
- Cross-experiment views: `outputs/experiment_comparison/absolute_accuracy.png` and `generalization_transition.png`.

The code is split by responsibility so individual pieces can be imported and tested without
starting an experiment:

- `grokking/data.py` - deterministic dataset splits and data loaders
- `grokking/network.py` - the transformer model
- `grokking/training.py` - training, evaluation, residuals, and hidden-state extraction
- `grokking/topology.py` - topology and neural-collapse metrics
- `grokking/plotting.py` - topology tracking graphs
- `grokking/analysis.py` - loading and summarizing saved histories
- `grokking/experiment.py` - configuration-driven orchestration and CLI
- `model.py` - backward-compatible entry point

## Setup and tests

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Show every configurable parameter with:

```powershell
python model.py --help
```

For example, run a smaller experiment and save its history, model, and graphs under
`outputs/demo`:

```powershell
python model.py --epochs 500 --input-range 113 --batch-size 256 `
  --log-interval 10 --tda-interval 50 --stage-exponents 1,2,3 `
  --output-dir outputs/demo
```

For Bash or SLURM, use backslashes instead of PowerShell backticks for line continuation.

The plot bundle contains training dynamics, persistence-diagram feature counts, long-lived
features, total persistence, Wasserstein shifts, distance to the dataset diagram, representation
geometry, and an accuracy/topology phase plot. Pass `--no-plots` to skip graph generation.
The bundle also includes true Betti curves for the latest TDA checkpoint. Unlike the raw
feature-count plot, a Betti curve counts only intervals that are alive at each filtration scale.

Example SLURM command:

```bash
srun python model.py \
  --device cuda \
  --epochs 10000 \
  --log-interval 10 \
  --tda-interval 100 \
  --stage-exponents 1,2,3 \
  --output-dir "outputs/${SLURM_JOB_ID}"
```

Regenerate graphs later from an existing history without retraining:

```bash
python pickle_analyser.py outputs/JOB_ID/grokking_history.pkl \
  --plot --plot-dir outputs/JOB_ID/plots
```

Programmatic callers can construct an `ExperimentConfig` and pass it to
`grokking.experiment.run_experiment`. Topology callables are injectable, allowing unit tests to
replace expensive persistent-homology calculations.

## Simple Agreement

Download the authors' low-diversity Simple Agreement data once, then train offline:

```powershell
python -m grokking.agreement
python model.py --task simple_agreement --epochs 500 --batch-size 512 `
  --entropy-interval 5 --tda-interval 25 --tda-max-samples 128 `
  --output-dir outputs/simple_agreement
```

Source: [Learning Syntax Without Planting Trees](https://github.com/kabirahuja2431/transformers-hg),
revision `4744caf2fac1cc94beb8775b9b36d3fbf517cbae`, grammar
`agreement_hr_agreement_linear`. The downloader saves source URLs and SHA-256 hashes;
the loader verifies file integrity. Downloaded files live in ignored `data/simple_agreement/`.
Use `--agreement-data-dir` for a different location.

This is an adaptation: each sentence is truncated before its main verb and the target
is that verb's number (`0=singular`, `1=plural`). For example, `the newt near our xylophones`
has target singular. Six positions hold up to five words, masked padding, and a final
readout token. There is no verb or sentence suffix in the input. The two-class output
avoids asking the model to guess which interchangeable verb the generator selected.

The authors' splits are retained, with duplicate prefixes removed and validation prefixes
already in training removed. The pinned data yields 25,810 training, 473 validation,
9,469 grammatical-generalization (`g1_test`), and 9,505 linear-rule (`g2_test`) prefixes.
The latter tests agreement with the nearest noun: **it is a shortcut diagnostic, not
grammatical correctness**. All four accuracies are plotted separately. `train_fraction`,
modulus, exponent, and input range apply only to arithmetic; arithmetic stage arguments
are rejected for language. No arithmetic dataset geometry is assigned to word IDs.

The supplied low-diversity grammar has no relative clauses: selecting the first noun's
number can solve this adapted task. This experiment tests generalization against a
nearest-noun shortcut, not unrestricted hierarchical syntax, and does not reproduce
the authors' language-model objective or guarantee delayed grokking.

## TinyStories

Prepare a small subset once, then train offline:

```bash
python -m pip install -r requirements.txt
python -m grokking.tinystories --train-stories 128 --validation-stories 128
python model.py --task tinystories --context-length 64 --train-examples 512 --validation-examples 512 --batch-size 64 --epochs 500 --entropy-interval 5 --tda-interval 25 --tda-max-samples 128 --output-dir outputs/tinystories
```

Uses [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), with
fixed UTF-8 byte contexts predicting the following byte (256 classes). This
adapts the existing single-target model; it is not the original subword
language-model setup. Contexts never cross story boundaries. Training and
validation use different stories; identical training contexts are excluded
from validation. Examples are sampled once from the prepared corpus using the
experiment seed and reused every epoch. Requested counts are capped by the
number of available unique examples.

Training and validation loss/accuracy are evaluated at the same checkpoint;
both loss curves are plotted. Entropy and topology remain available. A small
training sample encourages memorization; delayed generalization is not
guaranteed, and natural text need not reach 100% held-out accuracy. The downloader
records the upstream revision and file hashes, verified during offline loading.
`run_language.slurm` now runs this task; prepare or copy the data on the cluster first.

## Dyck-2 bracket classification

```bash
python model.py --task dyck --dyck-length 32 --train-examples 512 --validation-examples 512 --batch-size 64 --epochs 500 --entropy-interval 5 --tda-interval 25 --tda-max-samples 128 --output-dir outputs/dyck
```

This task classifies valid/invalid strings of `()` and `[]`. Both classes have
balanced opening/closing counts for each type and balanced nesting when bracket
types are ignored. Invalid examples swap two differently typed closing brackets,
so counting alone cannot solve the task. The generator is a constrained random
walk, not a uniform sample over all Dyck strings. Each split is balanced, unique,
fixed across epochs, and disjoint from the other split; the seed and generation
settings are saved in history. Length must be even and at least 4; split sizes
must be even. Small lengths may not support the requested number of unique examples.

The model reads all brackets plus a final readout token and predicts two classes.
Training and held-out loss/accuracy are measured at the same checkpoint; both
loss curves are plotted. Reduce `--train-examples` to encourage memorization.
This measures generalization to unseen strings at the same length, not longer
strings or deeper nesting explicitly. Delayed generalization is not guaranteed.
Entropy and topology tracking remain available; no download is required.

## Entropy and topology tracking

Both tasks now save complementary measurements:

- **Spectral entropy:** for each layer, center the final-position activations of a fixed
  training probe and compute covariance `C = X.T @ X / N` in float64. For eigenvalues
  `lambda`, use `p = lambda / sum(lambda)` and `H = -sum(p * ln(p))`. Save `H`,
  `H / ln(d_model)`, effective rank `exp(H)`, total variance, and the full spectrum.
  Activations are not standardized per coordinate for this measurement.
- **Persistent entropy:** separately for H0, H1, and H2, use positive finite bar
  lifetimes `l = death - birth` and compute `-sum((l / sum(l)) * ln(l / sum(l)))`.
  Also save entropy divided by `ln(number of positive bars)` and the bar count.
  Infinite and zero-length bars are excluded; a single positive bar has entropy zero.
- **Wasserstein shift:** the existing persistence-diagram distance from the preceding
  computed checkpoint, including matching disappearing/appearing features to the
  diagonal. It measures topological change, not entropy. A first checkpoint or failed
  comparison is unavailable (`NaN`); arithmetic stage changes reset the comparison.

Zero covariance and diagrams with no positive finite bars have **undefined entropy
(`NaN`)**, rather than being reported as evidence of entropy collapse. Topology failures
are saved with `topology_valid=False` and an error message. The TDA analysis uses a fixed
validation subsample and coordinate standardization, so persistent entropy and spectral
entropy describe different aspects of the representations. Persistent entropy is a
summary of bar-length diversity, not total model uncertainty or information content.

Spectral measurements run at initialization (epoch -1, optimizer step 0), every
`--entropy-interval` epochs, and after the final epoch. `--entropy-probe-size` defaults
to 512; the probe indices are saved and remain fixed even across arithmetic stages.
For interpreting normalized entropy, note that probes with `N <= d_model` impose a
sample-rank ceiling. Topology uses `--tda-interval` and `--tda-max-samples` (default 800);
pass `--tda-interval 0` to disable expensive TDA while retaining spectral measurements.

`grokking_history.pkl` stores `entropy` checkpoints, `entropy_definition`, optimizer
steps, parameter norms, dataset provenance/vocabulary, model options, and the original
topology diagrams. Persistent entropy is under each layer's `topology` metrics.
The plot bundle adds `spectral_entropy.png`, `persistent_entropy.png`, and
`normalized_persistent_entropy.png` alongside `topology_shift.png`.

These are exploratory diagnostics, not paper replications or a claimed universal
grokking threshold. Spectral terminology is informed by
[2604.13123](https://arxiv.org/abs/2604.13123) and
[2603.29262](https://arxiv.org/abs/2603.29262); persistence-lifetime entropy follows
the [persistent entropy literature](https://arxiv.org/abs/1605.02885).
## Algebraic structure measurements

The observational checkpoint extension measures equivalence-class geometry,
held-out algebraic probes, spectra, and actual-weight intertwining, with random
representation and separately trained task controls. See
[the mathematical guide and diagnostic commands](research/ALGEBRAIC_STRUCTURE.md).
Existing training and topology workflows are unchanged.

## Temporal Fourier analysis

Optional offline checkpoint analysis measures fixed-basis embedding, activation,
and logit spectra, temporal changes, arithmetic alignment, and reconstructed
representation topology. See [the methods and experiment launch guide](research/TEMPORAL_FOURIER.md)
for a p=7 pilot, multi-seed runs, controls, and cluster commands (`run_fourier.slurm`).
