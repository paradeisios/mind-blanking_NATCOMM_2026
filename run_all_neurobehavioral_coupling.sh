NJOBS=40

parcels=`python ./utils/lists/list_parcel.py`
gs=`python ./utils/lists/list_gs.py`
fit=`python ./utils/lists/list_fit.py`
metrics=`python ./utils/lists/list_metrics.py`
clusters=`python ./utils/lists/list_clusters.py`

n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`
n_clusters=`echo $clusters | wc -w`
n_metrics=`echo $metrics | wc -w`

echo "This will queue neurobehavioral coupling for ${n_metrics} metrics with ${n_clusters} clusters, across ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Starting work at $(date --iso-8601=minutes)"
    parallel -j $NJOBS --joblog ./jobs/job_neurobehavioral.log  --resume --resume-failed --tag --delay 0 python rs_analysis/run_neurobehavioral_coupling.py --metric={1} --cluster={2} --parcel={3} --gs={4} --fit={5} ::: $metrics ::: $clusters ::: $parcels ::: $gs ::: $fit
    echo "Finished work at $(date --iso-8601=minutes)"

fi
