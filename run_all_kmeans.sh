NJOBS=20

metrics=`python ./utils/lists/list_metrics.py`
parcels=`python ./utils/lists/list_parcel.py`
gs=`python ./utils/lists/list_gs.py`
fit=`python ./utils/lists/list_fit.py`
clusters=`python ./utils/lists/list_clusters.py`

n_metrics=`echo $metrics | wc -w`
n_clusters=`echo $clusters | wc -w`
n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`

echo "This will queue dynamic pattern generation for ${n_clusters} clusters across ${n_metrics} with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo

echo "Starting work at $(date --iso-8601=minutes)"

if [[ $REPLY =~ ^[Yy]$ ]]
then
    
    parallel -j $NJOBS --joblog kmeans_job.log --resume --resume-failed --tag --delay 0 python run_kmeans.py --metric={1}  --parcel={2} --gs={3} --fit={4} --cluster={5}  ::: $metrics ::: $parcels ::: $gs ::: $fit ::: $clusters

fi

echo "Finished work at $(date --iso-8601=minutes)"
