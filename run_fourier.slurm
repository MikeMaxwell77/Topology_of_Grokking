#!/bin/bash
#SBATCH --job-name=grok-fourier
#SBATCH --output=fourier_%j.out
#SBATCH --error=fourier_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=USCB-V100-32gb
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00

# Same environment as run_algebra.slurm. One independent model seed per job.
# sbatch --export=ALL,MODEL_SEED=42 run_fourier.slurm
# sbatch run_fourier.slurm analyze outputs/existing_run/train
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
modulus="${MODULUS:-113}"
if [[ ! "$modulus" =~ ^[0-9]+$ ]] || (( modulus < 2 )); then
    echo 'MODULUS must be an integer >= 2' >&2
    exit 2
fi
probe_size=256
if (( modulus * modulus < probe_size )); then
    probe_size=$((modulus * modulus))
fi
root="${RESULT_ROOT:-outputs/fourier_${SLURM_JOB_ID}}"
case "${1:-train}" in
  train)
    checkpoints="$root/train"
    srun python -u -m grokking.study train --device cuda --modulus "$modulus" \
        --probe-size "$probe_size" --seed "${MODEL_SEED:-42}" --output-dir "$checkpoints"
    ;;
  analyze)
    checkpoints="${2:?Pass a checkpoint directory}"
    ;;
  *) echo 'Expected train or analyze' >&2; exit 2 ;;
esac
# Dense Fourier cadence; topology/algebra can be submitted separately if the
# combined analysis exceeds the allocation. Never interpolate missing steps.
srun python -u -m grokking.fourier_study --checkpoints "$checkpoints/checkpoint_*.pt" --output-dir "$root/fourier" --logits --controls
srun python -u -m grokking.study_analysis --checkpoints "$checkpoints/checkpoint_*.pt" --output-dir "$root/topology"
srun python -u -m grokking.algebra_study analyze --checkpoints "$checkpoints/checkpoint_*.pt" --output-dir "$root/algebra"
srun python -u -m grokking.fourier_report --runs "$root" --output-dir "$root/report"
