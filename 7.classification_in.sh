NJOBS=16

lags=`python list_lags.py`
parcels=`python list_parcel.py`

n_lags=`echo $lags | wc -w`
n_parcels=`echo $parcels | wc -w`


echo "This will queue ${n_parcels} parcels with ${n_lags} lags each."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    parallel -j $NJOBS --joblog classification_in_job.log --resume --resume-failed --tag --delay 1 python 7.classification_in.py  --parcel={1}  --lag={2} ::: $parcels ::: $lags

fi

