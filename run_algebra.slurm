#!/bin/bash
#SBATCH --job-name=grok-algebra
#SBATCH --output=algebra_%j.out
#SBATCH --error=algebra_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=USCB-V100-32gb
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00

# From repo root:
#   sbatch run_algebra.slurm diagnostic
#   sbatch run_algebra.slurm train
#   sbatch run_algebra.slurm analyze outputs/existing_run/baseline
# Optional: sbatch --export=ALL,MODEL_SEED=43,ANALYSIS_STRIDE=1000 run_algebra.slurm train
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.1
source /work/apps/python3/anaconda/2023.9/etc/profile.d/conda.sh
conda activate topology
set -u

export CUDA_HOME=/work/apps/cuda/12.1
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

mode="${1:-diagnostic}"
result_dir="outputs/algebra_${SLURM_JOB_ID}"
echo "Mode: $mode; results: $result_dir"

case "$mode" in
    diagnostic)
        # CPU-only small wiring check: two seeds and five task controls.
        srun python -u -m grokking.algebra_study diagnostic --output-dir "$result_dir"
        exit 0
        ;;
    train)
        srun python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch is required"; print(torch.cuda.get_device_name(0))'
        checkpoint_dir="$result_dir/train"
        srun python -u -m grokking.study train --device cuda --threads 1 \
            --seed "${MODEL_SEED:-42}" --steps 40000 \
            --checkpoint-interval 50 --evaluation-interval 50 \
            --output-dir "$checkpoint_dir"
        ;;
    analyze)
        checkpoint_dir="${2:?Usage: sbatch run_algebra.slurm analyze CHECKPOINT_DIRECTORY}"
        ;;
    *)
        echo "Expected diagnostic, train, or analyze" >&2
        exit 2
        ;;
esac

# Retain dense training checkpoints, but initially analyze only 0, 5000, ...,
# plus the last saved checkpoint. Algebra and topology get exactly the same list.
# Pass paths as arguments; the Python selector never constructs shell code.
mapfile -t checkpoints < <(python - "$checkpoint_dir" "${ANALYSIS_STRIDE:-5000}" <<'PY'
from pathlib import Path
import sys
root, stride = Path(sys.argv[1]), int(sys.argv[2])
if stride <= 0:
    raise SystemExit('ANALYSIS_STRIDE must be positive')
paths = sorted(root.glob('checkpoint_*.pt'), key=lambda p: int(p.stem.split('_')[-1]))
for path in paths:
    if int(path.stem.split('_')[-1]) % stride == 0 or path == paths[-1]:
        print(path)
PY
)
if (( ${#checkpoints[@]} == 0 )); then
    echo "No checkpoints selected in $checkpoint_dir; check the directory and analysis stride" >&2
    exit 1
fi
printf 'Selected %s checkpoints for offline CPU analysis\n' "${#checkpoints[@]}"

srun python -u -m grokking.algebra_study analyze \
    --checkpoints "${checkpoints[@]}" --permutations 19 \
    --output-dir "$result_dir/algebra"
srun python -u -m grokking.study_analysis \
    --checkpoints "${checkpoints[@]}" --threads 1 \
    --output-dir "$result_dir/topology"
srun python -u -m grokking.algebra_report \
    --analyses "$result_dir/algebra" --topology-dirs "$result_dir/topology" \
    --output-dir "$result_dir/report"
echo "Complete: $result_dir/report/report.txt"
