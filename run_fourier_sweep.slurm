#!/bin/bash
#SBATCH --job-name=fourier-sweep
#SBATCH --output=fourier_sweep_%A_%a.out
#SBATCH --error=fourier_sweep_%A_%a.err
#SBATCH --array=0-19%4
#SBATCH --gres=gpu:1
#SBATCH --partition=USCB-V100-32gb
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00

# Submit from the repository root: sbatch run_fourier_sweep.slurm
# Override values (exactly four moduli and five seeds):
# MODULI='17 31 59 113' SEEDS='10 20 30 40 50' sbatch run_fourier_sweep.slurm
# Override concurrency: sbatch --array=0-19%2 run_fourier_sweep.slurm
# Preview every mapping locally without Slurm: bash run_fourier_sweep.slurm --dry-run
set -euo pipefail
read -r -a moduli <<< "${MODULI:-31 53 79 113}"
read -r -a seeds <<< "${SEEDS:-42 43 44 45 46}"
if (( ${#moduli[@]} != 4 || ${#seeds[@]} != 5 )); then
    echo 'Provide exactly four MODULI and five SEEDS, separated by spaces.' >&2
    exit 2
fi
declare -A seen_moduli=() seen_seeds=()
for value in "${moduli[@]}"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]] || (( value < 2 )); then
        echo 'Each modulus must be an integer >= 2 (without leading zeros).' >&2
        exit 2
    fi
    if [[ -n "${seen_moduli[$value]:-}" ]]; then
        echo 'Moduli must be distinct.' >&2; exit 2
    fi
    seen_moduli[$value]=1
done
for value in "${seeds[@]}"; do
    if [[ ! "$value" =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo 'Seeds must be nonnegative integers (without leading zeros).' >&2
        exit 2
    fi
    if [[ -n "${seen_seeds[$value]:-}" ]]; then
        echo 'Seeds must be distinct.' >&2; exit 2
    fi
    seen_seeds[$value]=1
done
if [[ "${1:-}" == '--dry-run' ]]; then
    for (( index=0; index<20; index++ )); do
        printf 'task=%02d modulus=%s seed=%s\n' "$index" "${moduli[index / 5]}" "${seeds[index % 5]}"
    done
    exit 0
fi
if (( $# != 0 )); then
    echo 'Usage: sbatch run_fourier_sweep.slurm OR bash run_fourier_sweep.slurm --dry-run' >&2
    exit 2
fi
task="${SLURM_ARRAY_TASK_ID:?Submit with sbatch run_fourier_sweep.slurm}"
if [[ ! "$task" =~ ^[0-9]+$ ]] || (( task > 19 )); then
    echo 'Array task ID must be between 0 and 19.' >&2; exit 2
fi
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MODULUS="${moduli[task / 5]}"
export MODEL_SEED="${seeds[task % 5]}"
export RESULT_ROOT="outputs/fourier_sweep_${SLURM_ARRAY_JOB_ID}/p${MODULUS}/seed${MODEL_SEED}"
printf 'Task %s: modulus=%s seed=%s output=%s\n' "$task" "$MODULUS" "$MODEL_SEED" "$RESULT_ROOT"
# Capture the selected grid per task for reproducibility; the underlying trainer
# records the full training configuration and source in every checkpoint.
mkdir -p "$RESULT_ROOT"
printf 'MODULI=%s\nSEEDS=%s\nTASK=%s\n' "${moduli[*]}" "${seeds[*]}" "$task" > "$RESULT_ROOT/sweep.txt"
exec bash run_fourier.slurm train
