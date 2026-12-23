#!/bin/bash
#SBATCH --job-name=m5y2026
#SBATCH --output=logs/preprocess_m5y2026_%j.out
#SBATCH --error=logs/preprocess_m5y2026_%j.err
#SBATCH --account=spitport
#SBATCH --qos=nf
#SBATCH --partition=gpil
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# Directory
dir_code="/home/ecme4047/ALBATROSS_code/python/"
dir_bash="/home/ecme4047/ALBATROSS_code/bash/"

# ---- init month (set this before running) ----
export INIT_MONTH=5          # <-- month of initialization, 1-12
export INIT_YEAR=2026          # <-- month of initialization, 1-12

# dask reads these from the environment at worker start
export DASK_DISTRIBUTED__WORKER__MEMORY__TARGET=0.80
export DASK_DISTRIBUTED__WORKER__MEMORY__SPILL=0.85
export DASK_DISTRIBUTED__WORKER__MEMORY__PAUSE=0.90

# keep the thread pools from oversubscribing the node
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Run job
module load rclone
bash ${dir_bash}/fc_download.sh

module reset
module load conda
conda activate xesmf_env
python ${dir_code}fc_regrid_seasfc_to_obs.py

module reset
module load prgenv/intel          # or: prgenv/gnu, cdo, etc.
module load python3               # ECMWF's python3 module
srun --cpu-bind=cores python3 ${dir_code}/fc_calibrate_seasfc_to_obs.py

module reset
module load conda
conda activate xesmf_env
python ${dir_code}fc_monthly_mean_forecast.py
python ${dir_code}fc_compute_spei.py

