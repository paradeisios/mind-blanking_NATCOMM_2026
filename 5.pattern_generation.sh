NJOBS=16

subs=`python list_subject.py`
parcels=`python list_parcel.py`
fits=`python list_fit.py`
gs=`python list_gs.py`

n_subs=`echo $subs | wc -w`
n_parcels=`echo $parcels | wc -w`
n_fit=`echo $fits | wc -w`
n_gs=`echo $gs | wc -w`

echo "This will queue ${n_subs} subjects with ${n_parcels} parcels each, ${n_fit} fits and ${n_gs} gs."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    parallel -j $NJOBS --joblog parcellation_job.log --resume --resume-failed --tag --delay 1 python 5.pattern_generation.py --sub={1}  --parcel={2} --fit={3} --gs={4} ::: $subs ::: $parcels ::: $fits ::: $gs

fi
