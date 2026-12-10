# Algebraic structure study

This extension asks whether class geometry, algebraic compatibility, and actual
linear operations change around generalization and topological transitions.
They are different observations. None establishes a causal necessity or identifies
a computational circuit by itself. The small diagnostic is a software check,
not evidence for or against grokking.

## Existing architecture and scope

The historical `experiment.py` uses `[a,b,exponent,modulus]` and labels
`(a*b+a+b) % p`; the exponent token does not change its labels. Its encoder has
LayerNorm and its output head has bias. It is preserved unchanged.

The controlled `study.py` instead uses each ordered residue pair once, inputs
`[a,b,equals]`, labels `(a+b) % p`, causal multihead attention, one bias-free
ReLU MLP, and residual additions. It has no LayerNorm or dropout. Full-batch
training saves initialization, weights, optimizer, splits, history, RNG states,
and provenance. This is the primary checkpoint source. The extension does not
change its source, configuration, checkpoints, or optimization trajectory.

`algebra.py` contains independent NumPy measurements; `algebra_study.py` extracts
and analyzes checkpoints and trains separate explicit controls;
`algebra_report.py` joins topology and compares seeds; `test_algebra.py` checks
mathematical examples and observational isolation.

Default extraction points are the equals-token post-block residual, post-ReLU
MLP activation, MLP branch output, and logits. `--operations` also observes actual
MLP input/pre-ReLU output and attention projection input/output through temporary
hooks. Hooks only read activations and are removed even if extraction fails.
The MLP branch output is **not** the residual sum. Last-token states are not
sufficient to test functional equivariance of an entire attention operation:
attention depends on all positions and on query/key interactions. The attention
projection test concerns its actual linear output projection only.

## Mathematics from first principles

Here `p` is the modulus (number of residues), `a` and `b` are input residues,
`x=(a,b)` is an input pair, and `f(x)` is its target. The symbol `mod` means the
remainder after division. For `p=3`, `(2+2) mod 3 = 1`. A class is the collection
of inputs with one target. The target-zero class for addition is
`{(0,0),(1,2),(2,1)}`. Equivalence means having the same target.

Let `h(x)` denote the observed vector at a particular measurement point. A vector
is a list of coordinates. Its squared norm `||v||²` is the sum of squared
coordinates. For example the squared distance between `[1,2]` and `[4,6]` is
`(1-4)²+(2-6)²=25`. A centroid is a coordinate-wise average.

Let `n` be the number of inputs in the chosen split; `c` indexes target classes;
`n_c` is a class count; `mu_c` is its centroid; `mu` is the whole-split centroid;
and `S_c` is the sum of squared distances of class members from `mu_c`.
For a class, the sum of squared distances over ordered distinct pairs is
`2*n_c*S_c`. To see this, expand each distance as two squared norms minus twice
their dot product; the dot products sum to the squared norm of the vector sum.
The same identity holds for the whole split. Thus:

* Within distance: `2*sum_c(n_c*S_c) / sum_c(n_c*(n_c-1))`.
* Between distance: subtract the within pair sum from
  `2*n*sum_x ||h(x)-mu||²`, then divide by the number of ordered between pairs.
* Separation `Q = 1 - within_distance/between_distance`.

Ordered and unordered conventions give the same mean here. Self pairs are
excluded, and large classes contribute more pairs. A class with two points
`[0]` and `[2]` has centroid `[1]`, scatter 2, two ordered pairs, and mean squared
pair distance `2*2*2/2=4`. If classes collapse to different centroids, within
distance is zero and Q is 1. Q may be negative. Missing pair categories and
zero between distance make Q undefined (`null` in JSON). A fully zero cloud
does not receive an artificially perfect Q.

Within population variance is `sum_c S_c/n`. Between population variance is
`sum_c n_c*||mu_c-mu||²/n`. They add to total population variance. Centroid
distances are Euclidean (not squared) and exported with class IDs. Centroid rank
uses equally weighted centroids centered around their unweighted mean.

For effective rank, the singular values of a matrix are its nonnegative stretch
factors along perpendicular directions. Square these values and divide by their
sum to obtain weights `w_i`; effective rank is
`exp(-sum_i w_i*log(w_i))`, where `log` is the natural logarithm. It is 0 for
a zero matrix, 1 for one supported direction, and 2 for two equally strong
directions. This is an energy-based rank, not a count of exactly nonzero values.

Silhouette compares each point's mean Euclidean distance to its own class with
its smallest mean distance to another class. Calling these `u` and `v`, the point
score is `(v-u)/max(u,v)`. A singleton contributes zero. Scores are undefined
when the sampled labels have fewer than two classes or every class is singleton.
The fixed seeded sample is capped at 256 by default; this is the silhouette of
that sample, not the exact complete-domain silhouette. It uses per-point
distance vectors rather than retaining a square distance matrix.

Permutation nulls shuffle the label-to-activation assignments within each split,
preserving class sizes. They export every null Q and a one-sided Monte Carlo
tail probability `(1 + number(null Q >= observed Q))/(1 + valid permutations)`.
The default 19 shuffles only resolve probabilities down to .05; use hundreds or
thousands for inference. The exchangeability assumption is a diagnostic null,
not a model of independent arithmetic input pairs. Multiple layers, checkpoints,
and metrics require a predeclared multiplicity strategy for confirmatory claims.

## Group probes and fitting

A group is a collection of operations with composition, identity, and inverses.
Addition residues form a group: adding one three times at `p=3` returns to the
start; adding two is its inverse. Translating `a` or `b` by one increments the
sum; doing both operations in either order has the same result.

Let `X` be a matrix whose rows are source activations; `Y` contains corresponding
translated activations; `A` is a square fitted matrix acting on row vectors;
`lambda` is a positive regularization coefficient fixed before evaluation;
and `n_fit` is the fitting-pair count. Fit without an intercept by minimizing
`||X*A-Y||_F²/n_fit + lambda*||A||_F²`. The subscript F means sum the squares of
all matrix entries. The solution solves
`(X^T*X+n_fit*lambda*I)*A=X^T*Y`, where T means transpose and I is the identity
matrix. An SVD implements the equivalent stable solution. This unconstrained
linear fit does not force cyclic eigenvalues. Row-vector A is the transpose of
the column-vector transformation T in the proposal.

The analysis seed reserves 20% (at least one) of operand rows and columns before
fitting either map. Fit edges must have both endpoints in the saved training
split and outside reserved rows/columns. Interior held-out edges have both
endpoints in the saved held-out split, also outside the reserve. Entire reserved
columns are orbit evaluations for the a operation; entire reserved rows are
orbit evaluations for the b operation. Neither their sources nor their targets
are used to fit either map. No hyperparameter is selected on these evaluations.
Split indices are exported, and empty fits/evaluations are explicit. The probe
fit split is distinct from the network's original optimization split: an orbit
can contain inputs the network trained on. This evaluates probe generalization,
not an entirely unseen-network-data claim. For composition on interior held-out
pairs, larger translations can end on training inputs; whole-orbit tests avoid
this probe leakage. Reflection tasks have multiple two-element cycles per
reserved row/column, so those evaluations contain entire cycles as well.

Normalized prediction error is `sum ||prediction-target||² / sum ||target||²`.
Zero target energy is undefined, even if the prediction is also zero. Cyclic
closure compares `X*A^p` with X; commutativity compares `X*A*B` with `X*B*A`;
composition compares `X*A^k` against actual translated activations for k=2 and
3, neither used in fitting. At p=3 these include identity; at other p they test
different powers. Errors are tested on observed vectors, not on arbitrary
unused coordinates. Numerical overflow makes closure undefined and records
`closure_finite=false`. An overflowing map cannot count as a successful closure.

For addition, target-preserving invariance compares activations at `(a+1,b-1)`
with `(a,b)`. Operand-map similarity compares the two predicted translated
activations. Neither is required of an arithmetic circuit's entire latent space:
it may preserve operand information or other useful coordinates.

Eigenvalues describe directions stretched/rotated by a linear map, including
complex-valued coordinates. A complex number has real and imaginary coordinates,
magnitude (distance from zero), and phase (angle). A 120-degree rotation has
eigenvalues `cos(120 degrees) +/- i*sin(120 degrees)`. Roots of unity are the
points `exp(2*pi*i*k/p)` for integers k from 0 to p-1; raising any to power p
gives 1. Eigenvalues of the fitted map, restricted to its fitting-supported span,
are recorded as real/imaginary pairs, magnitudes, phases, and distances to the
nearest root. Singular values, spectral conditioning, energy effective rank,
squared Frobenius norm (one explicit complexity measure), supported dimension,
and span leakage are also recorded. Conditioning is largest/smallest singular
value; a zero smallest value makes it undefined. The supported span is selected
from fitting data only using the conventional machine-precision SVD tolerance.
Compression into that span can hide leakage, so leakage is reported separately.
Norm complexity depends on coordinate scaling and is not a circuit-size measure.

## Actual operations and separate functional tests

Let W be an actual torch weight matrix with output-by-input coordinates. For row
vectors, compare `X*A*W^T` with `X*W^T*B`, normalized by the second expression's
energy. This tests a real weight on the observed support. Defaults test the MLP
output projection and unembedding. `--operations` adds the MLP input projection
and attention output projection. No fitted relationship is called a circuit.

`--functional-tests` is opt-in and writes a separately named secondary result:
`ReLU(X*A)` versus `ReLU(X)*B`, where ReLU replaces negative coordinates by zero.
This test requires hypothetical transformed activations, so it is excluded from
the primary observational outcomes. It does not modify model parameters,
gradients, training, or the primary activations.

## Controls and independently derived alternative symmetries

Every checkpoint can be compared to a fixed seeded random initialization; random
Gaussian vectors with identical shape; covariance-matched random vectors;
shuffled activation-to-input assignments; and shuffled target labels.
Covariance matching randomizes centered left singular vectors while preserving
the singular values and right singular vectors, hence the sample covariance,
mean, and energy effective rank (up to floating-point error). It does not match
higher-order distributions. Label shuffles affect equivalence metrics, not the
group probes that never consume target labels.

`train-control` supports separate networks trained on random lookup tables,
shuffled addition labels, ordinary integer addition, multiplication modulo p,
and the legacy `(ab+a+b) mod p`. It also supports addition to compare controls
under the same runner. Compare identical configs, splits, seeds, and budgets.
Control CLI defaults are intentionally tiny; the Python API accepts the full
existing `TopologyStudyConfig`. Control checkpoints do not implement resume;
the established primary study trainer remains the recommended long-run trainer.

Addition input translations are explicitly a negative candidate for random
tables, shuffled labels, and integer addition. Integer addition does not wrap:
at `(p-1,b)`, modular input increment changes its target by `1-p`, not 1.
Its appropriate exact symmetry is operand swap, which preserves the sum; both
integer addition and modular arithmetic also admit this swap. No finite cyclic
translation-equivariance claim is made for integer addition.
Held-out swap invariance is recorded separately, with an explicit flag indicating
whether the task actually has that target symmetry.

For modular multiplication, independently use `a -> -a mod p` and `b -> -b mod p`.
Either reflects the target `y -> -y mod p`; both together preserve the product.
Each operation has order two, not p, so its spectral roots are +1 and -1.
For the legacy task write `ab+a+b=(a+1)(b+1)-1`. Reflecting shifted operand
`a+1 -> -(a+1)` means `a -> -a-2 mod p`, and transforms the target to `-y-2`.
The corresponding b reflection has the same target effect; applying both
preserves the target. These order-two generators, composition powers, spectra,
and target-preserving invariance are measured for those tasks. Fixed points and
short cycles are included and can make probes easier. This family tests a
limited symmetry, not the entire multiplication algebra.

## Timing, topology, and uncertainty

Algebra files use completed optimizer steps, not epochs. A checkpoint may have
no behavior row if evaluation had a different cadence; it stays missing rather
than carrying forward accuracy. The full saved history supplies grokking timing.
Existing topology measurements, including diagrams and all historical H2/PCA
measurements, remain untouched. The study-specific topology analyzer measures
H0/H1; this extension does not invent H2 values or silently change its maxdim.

Predeclared descriptive onset rules require three consecutive measured
checkpoints: orbit-a translation or closure error <=.1; mean root distance <=.1;
complete-domain Q>=.5; or all outgoing orbit intertwining errors <=.1.
The report also records held-out accuracy >=.95 for five consecutive evaluations
using the existing behavior timing function. These are operational thresholds,
not calibrated significance cutoffs. A metric passing at initialization is a
baseline property, not evidence of learning. Null onsets are absent within the
observed budget; sparse sampling bounds event time only to a checkpoint interval.

`algebra_report` joins existing topology only when config, exact checkpoint paths,
and steps match. It aligns RMS-normalized H1 total finite persistence with Q.
A descriptive spike is a >=2-fold increase from the prior measurement above
1e-6; a collapse is a decrease to <=half from a prior value above 1e-6. All such
events and first-event minus translation-onset offsets are exported. Lead-lag
curves correlate first differences over a regular exact common grid, require
at least six checkpoints and four overlapping differences, and never interpolate
missing observations. Positive lag means topology follows geometry. No best lag
or causal claim is selected. These rules must be reconsidered on independent
pilot data before a confirmatory study; do not tune them to final test results.

Across seeds, runs are grouped by task/configuration and probe settings, with
model seed excluded. Duplicate seeds in a group are rejected. Event means,
sample standard deviations, and 2,000-resample percentile bootstrap 95% intervals
are exported. A single seed has no uncertainty interval. Absent events are
counted separately; intervals condition on observed events and can be biased by
censoring. Controls are compared descriptively at every layer/checkpoint and
the report explicitly counts cases failing to beat every activation control.
These heterogeneous controls do not form an exchangeable p-value distribution.

Alternative explanations include interpolation of finite activation sets,
target-label clustering, changing representation scale, covariance anisotropy,
regularization bias, low output dimension, non-normal maps with sensitive powers,
and shared training trends. Class geometry is representational geometry; fitted
maps test algebraic compatibility; intertwining concerns actual computation;
onsets describe training dynamics. Causal necessity remains untested.

## Cost, reproducibility, and commands

For N=p² inputs and width d, activations need O(N*d) storage, float64 = 8*N*d
bytes per cloud. At p=113, widths 128,512,128,113 need about 86 MiB combined,
before controls and work arrays. Additional operation clouds and covariance
matching increase this. Each SVD or ridge fit is roughly O(N*d²+d³) for N>=d;
group fitting uses smaller training subsets. Centroid distances need O(p²)
entries, not O(N²); equivalence moments cost O(N*d); silhouette with m sampled
points costs O(m²*d) and O(m*d) scratch. Permutations cost O(B*N*d), with B
shuffles. Controls multiply probe cost by approximately five, and wide MLP
spectra can dominate. The analyzer retains scalar/centroid/spectral records,
not every activation cloud, between checkpoints. SHA256 checkpoint hashing
currently reads one checkpoint into memory. Avoid launching all 801 default
checkpoints until a representative checkpoint has been timed on your hardware.

All analyses use float64 metrics, fixed local NumPy RNGs, fixed probe splits,
unchanged model weights in eval/no-grad mode, and an outer RNG-restoring context.
Manifests save metric source, options, package versions, exact splits, paths,
and checkpoint hashes. JSON forbids NaN/Infinity. Only load trusted local torch
checkpoints, consistent with the existing study's pickle-based checkpoint API.
New analysis/training/report destinations must be empty.

PowerShell examples (use fresh output directories):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_algebra.py
.\.venv\Scripts\python.exe -m grokking.algebra_study diagnostic --output-dir outputs/algebra_diagnostic
.\.venv\Scripts\python.exe -m grokking.algebra_study train-control --task addition --modulus 5 --steps 4 --output-dir outputs/algebra_diagnostic/train
.\.venv\Scripts\python.exe -m grokking.algebra_study analyze --checkpoints 'outputs/algebra_diagnostic/train/checkpoint_*.pt' --output-dir outputs/algebra_diagnostic/analysis --operations
.\.venv\Scripts\python.exe -m grokking.study_analysis --checkpoints 'outputs/algebra_diagnostic/train/checkpoint_*.pt' --output-dir outputs/algebra_diagnostic/topology
.\.venv\Scripts\python.exe -m grokking.algebra_report --analyses outputs/algebra_diagnostic/analysis --topology-dirs outputs/algebra_diagnostic/topology --output-dir outputs/algebra_diagnostic/report
```

For existing primary checkpoints, use the same `analyze` command against the
original study directory. For more tasks/seeds, run separate control directories
and pass their analysis directories together to `algebra_report --analyses`.
No expensive full grokking run is required or implied by these diagnostics.

## Implementation validation

The implementation passed all 45 repository unit tests, including 10 new algebra
tests. On this Windows machine, existing TemporaryDirectory fixtures require a
test process outside the restricted sandbox; their initial permission failures
were environmental. New algebra tests keep artifacts under ignored `outputs/`.

The diagnostic in `outputs/algebra_diagnostic_20261208` trained addition seeds
42 and 43 for four updates each and five alternative/control tasks for two
updates each, with p=7, residual width 8, and MLP width 12. All seven runs
completed; four existing topology series joined their exact algebra checkpoints.
At 62 of 64 evaluated layer/checkpoint combinations, the observed a-orbit
translation error did not beat every activation control. This is a software
diagnostic and illustrates poor discrimination at initialization/early training;
it is not evidence about mature arithmetic networks or grokking. Four updates
cannot establish generalization onsets or long lead-lag relationships.

The exact cyclic, exact rotation, full-rank random interpolation, low-rank,
collapsed, and irrelevant-dimension tests all passed. Known compatible and
incompatible weight maps were distinguished. Checkpoint analysis preserved
checkpoint bytes and restored global Torch RNG state. The opt-in functional
ReLU tests and extra operation hooks were exercised on the tiny test run.
