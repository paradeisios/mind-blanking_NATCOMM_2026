NJOBS=1

parcels=`python ./utils/lists/list_parcel.py`
gs=`python ./utils/lists/list_gs.py`
fit=`python ./utils/lists/list_fit.py`
clusters=`python ./utils/lists/list_clusters.py`
metrics=`python ./utils/lists/list_metrics.py`

n_metrics=`echo $metrics | wc -w`
n_clusters=`echo $clusters | wc -w`
n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`

echo "This will queue kmeans for ${n_clusters} clusters across ${n_metrics} metrics with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo


if [[ $REPLY =~ ^[Yy]$ ]]
then
    
    echo "Starting RS work at $(date --iso-8601=minutes)"
    parallel -j $NJOBS --joblog ./jobs/job_kmeans.log  --resume --resume-failed --tag --delay 0 python rs_analysis/run_kmeans.py --parcel={1} --gs={2} --fit={3} --metric={4}  --cluster={5} ::: $parcels ::: $gs ::: $fit ::: $metrics ::: $clusters 
    echo "Finished RS work at $(date --iso-8601=minutes)"

fi


