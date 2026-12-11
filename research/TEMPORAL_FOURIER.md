# Temporal Fourier study: methods and launch guide

This extension analyzes trusted local `grokking.study` and `algebra_study`
checkpoints offline. It does not change weights, gradients, or forward activations.
All times are completed optimizer steps (full-batch updates), not dataset epochs.
The one-block study exposes last-token MLP activation, MLP output, and post-block
residual; integer embeddings exclude the separator token. The older
`TinyTransformer`/pickle pipeline has a different architecture and checkpoint
schema and is not silently treated as the same experiment.

## Basis and independently derived task expectations

A vector is a function on the cyclic integers. The usual coordinates describe its
value at each integer; Fourier coordinates describe its inner products with
fixed waves `exp(2 pi i k n/p)/sqrt(p)`. The waves are orthonormal because the sum
of a nontrivial p-th root of unity and all its powers is zero. Consequently
`F* F = I`: the transform is invertible and preserves squared length (Parseval).
It neither learns nor rotates its basis between checkpoints. Hidden feature
indices have no cyclic meaning and are never Fourier transformed.

For `h(a,b)=g(a+b)`, substitute `s=a+b` in the 2D transform:
`sum_s g(s) exp(-2pi i ka s/p) sum_b exp(-2pi i (kb-ka)b/p) / p`.
The second sum vanishes unless `ka=kb`. For `g(a-b)`, substituting `s=a-b`
instead gives `kb=-ka`. For `L=g(a+b-c)`, let `s=a+b-c`; the remaining sums
require `kb=ka` and `kc=-ka`. Indices are always modulo p.

Integer addition has no periodic output class axis: its `2p-1` logits deliberately
skip 3D cyclic analysis. A function of the *integer* sum need not lie on the
modular diagonal because wrapping changes its value. Multiplication is not
invariant under sum-preserving translations; no sum-diagonal support follows.
The legacy task is `(a+1)(b+1)-1`, also not a function of the modular sum.
For the actual squared-power control, answer character k is
`exp(2pi i k a²/p) exp(2pi i k b²/p)`, whose operand transforms are quadratic
exponential sums, generally spread over frequencies, rather than a diagonal.
Random tables and shuffled labels have no imposed arithmetic support. Balanced
random signals have broadly distributed expected energy; finite random draws
can still concentrate. Shuffling natural token order destroys the arithmetic
coordinate interpretation while preserving the observed points.

The historical dataset's docstring mentions power but its implemented target is
`(ab+a+b)%p`. `legacy_polynomial` preserves that target. `modular_power` is an
explicit new squared-power control, not a claim that historical runs used it.

## Measurement definitions and interpretation

These definitions are the specification for `fourier.py`; numerical tests check
them against known signals independently of trained outcomes.

* Energy is squared coefficient magnitude summed over features. Absolute energy
  measures scale; dividing by total energy measures allocation. DC describes the
  mean, not oscillation. Real signals pair k with -k; we sum each pair once.
  Self-conjugate DC and even-p Nyquist bins are counted once. For p=7, one cosine
  has energy in bins 1 and 6 but represents **one** real frequency component.
* Entropy is `-sum(q log q)`; normalized entropy divides by log of *all eligible
  conjugate bins*, including bins with zero energy. Effective count is exp of
  unnormalized entropy, and participation is `1/sum(q²)`. Two equally energetic
  pairs have entropy log(2), effective count 2, and participation 2. Small values
  show concentration, which alone does not imply generalization. Both including
  and excluding DC are saved. Zero-energy distributions return null statistics.
* Top-1/3/5 concentration sums dynamically ranked pair energies. Rankings and
  dominant IDs are saved; overlap compares top sets. This is descriptive
  selection. `--fixed-frequencies discovery.json` instead accepts a layer-to-list
  mapping, e.g. `{"embedding": [[1], [2]]}`, fixed using separate discovery runs.
  It saves fixed concentration separately. Do not select these from evaluation
  runs and call the result predictive.
* Sum/difference/task-line alignment divides region energy by non-DC energy;
  absolute region energy is also saved. High alignment supports dependence on
  that input combination; it does not prove how the network computes answers.
  At p=2 sum and difference coincide; those named regions may overlap and are
  not to be summed. Operand-only, mixed, and other-mixed masks are explicit.
* TV is half the L1 distance between normalized spectra. JS is their mean KL
  divergence to the midpoint, using natural logs. TV lies in [0,1], JS in
  [0,log(2)]. High values mean redistribution, not necessarily competition.
  Undefined comparisons to a zero-energy representation are null.
* Velocity is coefficient Frobenius displacement divided by actual step gap.
  Normalized velocity divides by previous coefficient norm. Per-frequency
  velocity and absolute energy growth are saved in NPZ. Parseval makes total
  velocity equal to original-space velocity: its additional information is the
  decomposition by frequency. Speed acceleration divides consecutive speed
  differences by the distance between interval midpoints, handling unequal
  spacing. This scalar is not a vector second derivative.
* Phase change uses `angle(current * conjugate(previous))` above a relative
  magnitude threshold 1e-8 and reports mean cosine. Near-zero phases are excluded.
  Principal-angle affinity compares real/imaginary feature spans per frequency,
  averaged over supported frequencies; one means coincident spans, zero means
  orthogonal spans. Changes of feature coordinates can change phases, velocity,
  and span affinity without changing total frequency energy. There is no
  cross-checkpoint feature alignment correction.
* Reconstruction retains whole conjugate pairs then applies the exact inverse
  FFT. Original, dominant, nondominant, individual, sum-aligned, and off-diagonal
  clouds use the same checkpoint probe indices and separate RMS normalization.
  Saved diagrams and Betti curves are observational geometry, not causal tests.
  Nonconstant topology can change merely because distances change.

## Start on Windows

From the repository root, use the existing environment explicitly. The system
`python` alias may point at the Microsoft Store rather than this environment.

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -p test_fourier.py

# Tiny wiring diagnostic: initialization and steps 2,4. Not a grokking test.
python -m grokking.study train --modulus 7 --d-model 8 --n-heads 2 --d-ff 12 --probe-size 16 --steps 4 --checkpoint-interval 2 --evaluation-interval 2 --output-dir outputs/my_fourier_pilot/train
python -m grokking.fourier_study --checkpoints 'outputs/my_fourier_pilot/train/checkpoint_*.pt' --output-dir outputs/my_fourier_pilot/fourier --logits --controls --reconstructions
python -m grokking.study_analysis --checkpoints 'outputs/my_fourier_pilot/train/checkpoint_*.pt' --output-dir outputs/my_fourier_pilot/topology
python -m grokking.algebra_study analyze --checkpoints 'outputs/my_fourier_pilot/train/checkpoint_*.pt' --output-dir outputs/my_fourier_pilot/algebra
python -m grokking.fourier_report --runs outputs/my_fourier_pilot --output-dir outputs/my_fourier_pilot/report
```

Use fresh destinations; existing results are never overwritten. To reproduce the
already executed diagnostic, inspect `outputs/fourier_diagnostic/` locally.
Checkpoint globs must remain quoted so the Python CLI expands them consistently.

## Primary multi-seed study

### Four moduli by five seeds on Slurm

From the repository root on the cluster, submit all 20 experiments with:

```bash
sbatch run_fourier_sweep.slurm
```

Defaults are moduli **31, 53, 79, 113** and model seeds **42, 43, 44, 45, 46**.
The array runs at most four jobs concurrently, each requesting one GPU, 64 GiB
RAM and 48 hours. Each task runs 40,000 full-batch updates with checkpoint and
evaluation cadence 50, then Fourier with logits/activation controls, topology,
algebra, and a per-run report. Model dimensions, optimizer and split seed are
fixed across the grid. Training split size changes with p²; equal update budgets
do not imply equal example counts or wall times. No task controls or expensive
Fourier reconstruction topology are launched by this sweep.

```bash
# Preview all 20 modulus/seed mappings without submitting anything:
bash run_fourier_sweep.slurm --dry-run
# Choose different values (exactly four distinct moduli and five distinct seeds):
MODULI='17 31 59 113' SEEDS='10 20 30 40 50' sbatch run_fourier_sweep.slurm
# Limit to two concurrent runs:
sbatch --array=0-19%2 run_fourier_sweep.slurm
# Monitor your jobs:
squeue -u "$USER"
```

Results are isolated under
`outputs/fourier_sweep_ARRAYJOBID/pMODULUS/seedSEED/`, with `train/`, `fourier/`,
`topology/`, `algebra/`, `report/`, and `sweep.txt` recording the grid selection.
Logs are `fourier_sweep_ARRAYJOBID_TASKID.out` and `.err` in the submission
directory. Each modulus gets task indices 0–4, 5–9, 10–14, or 15–19 respectively;
the index within each group chooses the seed. GPU training and subsequent CPU
analysis share the same allocation, so dense analysis may exceed the time limit.
Estimate disk before submitting, for example
`python -m grokking.study estimate --modulus 113`, and sum estimates for all four
moduli times five seeds. Once all jobs finish, combine the runs with:

```bash
# Replace 12345 with the array job ID printed by sbatch.
python -m grokking.fourier_report --runs outputs/fourier_sweep_12345/p*/seed* --output-dir outputs/fourier_sweep_12345/comparison
```

The report keeps uncertainty groups separate for each modulus. A failed task
does not delete or overwrite completed runs. For an incomplete run, use the
trainer's documented resume command with its exact saved configuration; blindly
resubmitting into a populated output directory is rejected.

First inspect storage estimates. Default p=113, d=128/512, 40,000 steps and cadence
50 produce 801 checkpoints, so provision disk using `study estimate` before training.
The default train split is .3 and fixed across model seeds. Use at least five
independent model seeds; preregister any changes in hyperparameters or event criteria.

```powershell
python -m grokking.study estimate
foreach ($modelSeed in 42,43,44,45,46) {
    $runRoot = "outputs/fourier_primary/seed$modelSeed"
    python -m grokking.study train --seed $modelSeed --device cuda --output-dir "$runRoot/train"
    python -m grokking.fourier_study --checkpoints "$runRoot/train/checkpoint_*.pt" --output-dir "$runRoot/fourier" --logits --controls
    python -m grokking.study_analysis --checkpoints "$runRoot/train/checkpoint_*.pt" --output-dir "$runRoot/topology"
    python -m grokking.algebra_study analyze --checkpoints "$runRoot/train/checkpoint_*.pt" --output-dir "$runRoot/algebra"
}
python -m grokking.fourier_report --runs outputs/fourier_primary/seed42 outputs/fourier_primary/seed43 outputs/fourier_primary/seed44 outputs/fourier_primary/seed45 outputs/fourier_primary/seed46 --output-dir outputs/fourier_primary/report
```

Use `--device cpu` if CUDA is unavailable. Training supports `--resume` with the
same configuration, source, device and thread count. Fourier analysis runs on CPU
using batched existing extraction; it retains only previous coefficients and
current arrays. It never moves whole activation histories between CPU/GPU.
Disable Fourier entirely by omitting its command. Analyze a sparse checkpoint
subset for expensive `--reconstructions --maxdim 2`; do not accidentally redefine
the primary temporal cadence by using that sparse subset for onset inference.

On the existing cluster, `run_fourier.slurm` uses the same environment and
partition as `run_algebra.slurm`. From the repository root:

```bash
for seed in 42 43 44 45 46; do
  sbatch --export=ALL,MODEL_SEED=$seed run_fourier.slurm
done
# Analyze saved checkpoints without training again:
sbatch run_fourier.slurm analyze outputs/existing_run/train
```

Each job writes `outputs/fourier_JOBID/`. Cluster execution has not been tested
from this Windows environment; confirm partition/environment availability on
the cluster. Dense algebra/topology may need separate jobs beyond 48 hours.

## Controls

Step zero is the random-initialization control. `--controls` adds random Gaussian
activations, exact sample-covariance/effective-rank matched activations, shuffled
point assignments, and fixed shuffled arithmetic token ordering at every step.
These are analytic controls, not new training tasks.

For task controls, `algebra_study.train_control` accepts a full
`TopologyStudyConfig` in Python. Its CLI intentionally makes tiny diagnostic
models; do not use those small models as the matched full-study control.
Example full-configuration control:

```python
from dataclasses import replace
from grokking.config import TopologyStudyConfig
from grokking.algebra_study import train_control
for task in ('random_lookup', 'shuffled_labels', 'integer_addition',
             'subtraction', 'multiplication', 'legacy_polynomial', 'modular_power'):
    for seed in (42,43,44,45,46):
        train_control(replace(TopologyStudyConfig(), seed=seed),
                      f'outputs/fourier_controls/{task}/seed{seed}/train', task=task)
```

This existing control trainer runs on CPU and has no resume support. Apply the
Fourier CLI to each run separately; use the same architecture, split, optimizer,
budget, and cadence as the primary study. The existing group analyzer's addition
translations are negative candidates for subtraction/power, not task-specific
group claims. Do not pool different tasks or configurations into one uncertainty
estimate. Historical TinyTransformer checkpoints require a separate extraction
adapter before comparing architectures.

## Costs, outputs, and statistics

The manifest estimates working arrays before full-domain extraction and enforces
`--memory-mib` (default 2048). This is an estimate, not an allocator guarantee.
Complex128 spectra cost 16 bytes/coefficient, real arrays 8. Hidden FFT time scales
as O(p² d log p), logit time as O(p³ log p), hidden storage O(p² d), logit storage
O(p³). At p=113 logits alone are approximately 11 MiB real / 22 MiB complex;
temporaries, previous spectra, extraction, controls, and plotting add substantial
overhead. Persistence can dominate runtime, especially H2; start with 16 probes
in the pilot. Covariance controls use SVD and also add cost. NPZ compression does
not reduce peak working memory. No full experiment is launched automatically.

Per-checkpoint JSON saves summaries and checkpoint SHA256; NPZ saves full absolute
spectra, conjugate IDs and energies, rankings, growth and frequency velocities.
Normalized spectra are exactly recoverable as power / total (undefined at zero).
PNG outputs include metrics, frequency-time heatmaps, final hidden 2D spectra,
and report alignment plots; all checkpoint spectra remain available numerically.
The report joins exact steps, verifies algebra checkpoint hashes, retains complete
topology and group fields (including Wasserstein, distances, PCA summaries where
the upstream analyzer provides them), and estimates event uncertainty across
independent seeds rather than across checkpoints. Use matching topology output
from the same run only. Group compatibility, Fourier concentration, and actual
implementation of group operations are separate claims.

Frequency trajectory PNGs show absolute energy and rank for the strongest eight
non-DC pairs encountered over the observed trajectory. This retrospective choice
is for plotting only. Appearance/disappearance uses a declared 1% share of
nonconstant pair energy, distinct from top-set overlap.

Preregistered defaults: concentration onset is non-DC top-3 conjugate-pair mass
at least .8 for three consecutive analyzed checkpoints; sum onset is alignment
at least .8 for three checkpoints. Onsets are the start of the qualifying window,
known only at its end. For tiny p, top-3 can be trivial; these thresholds are
diagnostic defaults, not calibrated evidence against controls. Grokking uses the
existing heldout accuracy >=.95 for five evaluations, with memorization >=.99;
the poor plateau criterion is documented in the behavioral manifest. A crossing
without a delayed plateau is generalization, not automatically delayed grokking.
Null events mean absent within the observed budget. Max TV and max speed use the
first maximum. Lead-lag correlations use first differences on a regular exact
step grid, with no checkpoint-level significance tests. Bootstrap intervals are
over independent model seeds, conditional on the fixed data split.

Topological spikes/collapses reuse the existing exploratory algebra-report rule:
successive H1 finite persistence >=2x / <=.5x, with prior persistence >1e-6.
The report records first events, offsets from Fourier onset and seed uncertainty.
This rule is cadence-sensitive, not a validated universal topology detector.
Predictive evaluation and eigen/Fourier subspace correspondences remain separate
research analyses; the report does not claim a causal mechanism or predictive model.
Keep discovery and validation seeds separate, report all censored/negative runs,
and consider scale growth, feature rotations, mean shifts, finite sampling, task
imbalance, and training instability as alternative explanations. A clean
frequency diagonal can be present without a narrow spectrum, and a narrow
spectrum can arise without arithmetic generalization.
