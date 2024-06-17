NJOBS=16

subs=`python list_subject.py`
parcels=`python list_parcel.py`


n_subs=`echo $subs | wc -w`
n_parcels=`echo $parcels | wc -w`

echo "This will queue ${n_subs} subjects with ${n_parcels} parcels each."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    parallel -j $NJOBS --joblog parcellation_job.log --resume --resume-failed --tag --delay 1 python 5.pattern_generation.py --sub={1}  --parcel={2} ::: $subs ::: $parcels 

fi
