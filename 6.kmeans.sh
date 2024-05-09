NJOBS=10

clusters=`python list_clusters.py`
parcels=`python list_parcel.py`

n_clusters=`echo $clusters | wc -w`
n_parcels=`echo $parcels | wc -w`

echo "This will queue ${n_clusters} clusters across ${n_parcels} parcels."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    parallel -j $NJOBS --joblog kmeans_job.log --resume --resume-failed --tag --delay 1 python 6.kmeans.py  --cluster={1}  --parcel={2} ::: $clusters ::: $parcels

fi
