NJOBS=2

parcels=`python ./utils/lists/list_parcel.py`
gs=`python ./utils/lists/list_gs.py`
fit=`python ./utils/lists/list_fit.py`
items=`python ./utils/lists/list_items.py`   
models=`python ./utils/lists/list_models.py`   
samples=`python ./utils/lists/list_samples.py`   

n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`
n_items=`echo $items | wc -w`
n_models=`echo $models | wc -w`
n_samples=`echo $samples | wc -w`

echo "This will queue classification for ${n_samples} samples and ${n_items} states across ${n_models} models with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]
then
    
    echo "Starting work at $(date --iso-8601=minutes)"
    parallel -j $NJOBS --joblog ./jobs/job_classification.log  --resume --resume-failed --tag --delay 0 python run_classification.py --lag=0 --parcel={1} --gs={2} --fit={3} --item={4}  --model={5} --sample={6} ::: $parcels ::: $gs ::: $fit ::: $items ::: $models ::: $samples  
    echo "Finished work at $(date --iso-8601=minutes)"

fi