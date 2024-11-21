NJOBS=15

parcels=`python ../utils/lists/list_parcel.py`
gs=`python ../utils/lists/list_gs.py`
fit=`python ../utils/lists/list_fit.py`
metrics=`python ../utils/lists/list_metrics.py`
clusters=`python ../utils/lists/list_clusters.py`
sw_metrics=`python ../utils/lists/list_sw_metrics.py`

n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`
n_metrics=`echo $metrics | wc -w`
n_clusters=`echo $clusters | wc -w`
n_sw=`echo $sw_metrics | wc -w`

echo "This will queue ${n_metrics} metrics and ${n_clusters} clusters with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options and ${sw_metrics} sw metrics."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Starting work at $(date --iso-8601=minutes)"
    parallel -j $NJOBS --joblog ../jobs/job_stats_cca.log  --resume --resume-failed --tag --delay 0 Rscript run_cca_stats_fit.R --parcel={1} --gs={2} --fit={3} --sw={4} --metric={5} --cluster={6} ::: $parcels ::: $gs ::: $fit ::: $sw_metrics ::: $metrics ::: $clusters
    echo "Finished work at $(date --iso-8601=minutes)"
fi