# mb_monash

## Project Description

## Execution Options

The `envs` folder contains all the `conda` environments used to develop the code. Please note that 

`fmriprep-env.yml` is used for  
   1. `01_run_fmriprep_plus.sh`

`monash-env.yml` is used for  
   1. `02_run_denoising.sh`
   2. `03_run_all_gs.sh`
   3. `04_run_all_patterns.sh`
   4. `07_run_all_cca_df_creators.sh`
   5. `stats/run_all_coupling_stats.sh`
   6. `stats/run_all_gs_stats.sh`

`pycluster-env.yml` is used for  
   1. `05_run_all_kmeans.sh`
   2. `05_run_all_neurobehavioral_coupling.sh`

`cca-env` is used for 
   1. `stats/run_all_cca_stats.sh`

**PLEASE MIND TO CHANGE THE NUMBER OF NJOBS AT THE TOP OF THE `.sh` FILES TO ACCOMODATE YOUR COMPUTER CAPACITY**

Each analysis comes with a python `.py` script that executes the analysis across one set of parameters and one `.sh` file that executes one analysis across all possible permutations.

You can find all analysis parametrization in `utils/lists`.

Example of `.py` execution

```
mamba activate monash-env
python run_patterns.py --subject sub-205 --parcel 100 --gs no --fit no
```

Example of `.sh` execution

```
mamba activate monash-env
bash run_all_patterns.sh
```

## Publication

The associated preprint can be found at:

The published manuscript can be found at:

## Contact

- Corresponding author: [a.demertzi@uliege.be](a.demertzi@uliege.be)
- Development: [paradeisios.boulakis@uliege.be](paradeisios.boulakis@uliege.be)

## License