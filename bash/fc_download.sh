#!/bin/bash

YEAR=2027
MONTH=1

DIR_FC="/ec/res4/scratch/ecme4047/C3S_seasonal"
DIR_MSWEP="/ec/res4/scratch/ecme4047/MSWEP"
DIR_ERA5="/ec/res4/scratch/ecme4047/ERA5-Land"


# Download forecast data

sed -i -e "s/^INIT_YEAR=.*/INIT_YEAR=${YEAR}/" -e "s/^INIT_MONTH=.*/INIT_MONTH=${MONTH}/" ${DIR_FC}/run_one_request.sh
bash ${DIR_FC}/run_one_request.sh


# Download ERA5-Land data

MONTH_PREV=$((10#$MONTH - 1))
YEAR_PREV=$YEAR
if [ "$MONTH_PREV" -eq 0 ]; then
    MONTH_PREV=12
    YEAR_PREV=$((YEAR - 1))
fi

sed -i -e "s/^YEAR=.*/YEAR=${YEAR}/" -e "s/^MONTH=.*/MONTH=${MONTH}/" ${DIR_ERA5}/run_one_request.sh
bash ${DIR_ERA5}/run_one_request.sh
sed -i -e "s/^YEAR=.*/YEAR=${YEAR_PREV}/" -e "s/^MONTH=.*/MONTH=${MONTH_PREV}/" ${DIR_ERA5}/run_one_request.sh
bash ${DIR_ERA5}/run_one_request.sh

# Update MSWEP sync

echo "Updating MSWEP directories using rclone"

bash ${DIR_MSWEP}/sync_Past_MSWEP.sh
bash ${DIR_MSWEP}/sync_NRT_MSWEP.sh

echo "Data Download is completed for forecast init ${MONTH} ${YEAR}"

