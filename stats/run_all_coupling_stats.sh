NJOBS=20

parcels=`python ../utils/lists/list_parcel.py`
gs=`python ../utils/lists/list_gs.py`
fit=`python ../utils/lists/list_fit.py`
state=`python ../utils/lists/list_items.py`
lags=`python ../utils/lists/list_lags.py`
metrics=`python ../utils/lists/list_metrics.py`
clusters=`python ../utils/lists/list_clusters.py`

n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`
n_state=`echo $state | wc -w`
n_lags=`echo $lags | wc -w`
n_metrics=`echo $metrics | wc -w`
n_clusters=`echo $clusters | wc -w`

echo "This will queue ${n_state} states at ${n_metrics} metrics and ${n_clusters} clusters with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options and ${n_lags} lags."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Starting work at $(date --iso-8601=minutes)"
    parallel -j $NJOBS --joblog ../jobs/job_stats_neurobehavioral.log  --resume --resume-failed --tag --delay 0 Rscript run_coupling_stats.R --parcel={1} --gs={2} --fit={3} --state={4} --lag={5} --metric={6} --cluster={7} ::: $parcels ::: $gs ::: $fit ::: $state ::: $lags ::: $metrics ::: $clusters
    echo "Finished work at $(date --iso-8601=minutes)"
fi