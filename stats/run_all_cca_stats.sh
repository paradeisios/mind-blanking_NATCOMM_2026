NJOBS=60

parcels=`python ../utils/lists/list_parcel.py`
gs=`python ../utils/lists/list_gs.py`
fit=`python ../utils/lists/list_fit.py`
metrics=`python ../utils/lists/list_metrics.py`
clusters=`python ../utils/lists/list_clusters.py`
sw_metrics=`python ../utils/lists/list_sw_metrics.py`
lags=`python ../utils/lists/list_lags.py`

n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`
n_metrics=`echo $metrics | wc -w`
n_clusters=`echo $clusters | wc -w`
n_sw=`echo $sw_metrics | wc -w`
n_lags=`echo $lags | wc -w`

echo "This will queue ${n_metrics} metrics and ${n_clusters} clusters with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options, ${n_sw} sw metrics and ${n_lags}."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Starting work at $(date --iso-8601=minutes)"
    parallel -j $NJOBS --joblog ../jobs/job_stats_cca.log  --resume --resume-failed --tag --delay 0 Rscript run_cca_stats_fit.R --parcel={1} --gs={2} --fit={3} --metric={4} --cluster={5} --sw={6} --lag={7} ::: $parcels ::: $gs ::: $fit ::: $metrics ::: $clusters ::: $sw_metrics ::: $lags
    echo "Finished work at $(date --iso-8601=minutes)"
fi
