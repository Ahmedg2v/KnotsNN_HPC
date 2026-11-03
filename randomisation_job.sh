#!/bin/bash
#SBATCH --array=0-999
#SBATCH --time=12:00:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1

module purge
module load bear-apps/2023a
module load Python/3.11.3-GCCcore-12.3.0
source venv/bin/activate

python -u randomisation_HPC.py $SLURM_ARRAY_TASK_ID 3_1