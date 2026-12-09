PATH=/usr/bin:/bin
0 3 5 * * /usr/bin/sbatch --wrap="/home/ecme4047/ALBATROSS_code/bash/touch_all_files.sh /ec/res4/scratch/ecme4047" --job-name=touch_scratch --output=/home/ecme4047/ALBATROSS_code/slurm/logs/touch_scratch.%j.out
