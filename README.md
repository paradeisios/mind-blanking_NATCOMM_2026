# Replication code for "Distinct cortical profiles underlie the reportability of thought-free experiences"

## Highlights

- Replication code for "Distinct cortical profiles underlie the reportability of thought-free experiences"
- Publication: [https://www.nature.com/articles/s41467-026-79783-0](https://www.nature.com/articles/s41467-026-79783-0)
- Preprint: [https://www.biorxiv.org/content/10.1101/2025.10.14.681984v2](https://www.biorxiv.org/content/10.1101/2025.10.14.681984v2)
- Data and results: [https://doi.org/10.58119/ULG/4LEK9M](https://doi.org/10.58119/ULG/4LEK9M)
- Optimized for parallel + single file execution.

## Overview

Mind blanking (MB) refers to moments of seemingly no reportable thought content, challenging the view of a constant thought-full mind. What remains unclear is which brain modes can lead to MB and why. Here, we aimed at delineating the nuances of MB by combining EEG–fMRI with experience-sampling of thought content and self-reported vigilance. Using a dynamic framework, we show that MB is linked to a “rich” fMRI connectivity pattern of regional anticorrelations, while low vigilance is linked to a “simple” pattern of overall positive connectivity. Put together, an interaction appears: when people are alert, connectivity around MB resembles the hyperconnected pattern, indicating that the neuronal correlates of MB depend on vigilance levels. This hyperconnected pattern further correlated with EEG slow-wave-like activity, tying MB’s topology to sleep-like electrophysiology. We conclude that MB’s neurophysiological correlates vary with vigilance, and a more refined characterisation of the neuronal correlates of thought-free states exists.

## Authors

- Paradeisios Alexandros Boulakis [paradeisios.boulakis@uliege.be](paradeisios.boulakis@uliege.be)
- Anikó Kusztor [aniko.kusztor@monash.edu](aniko.kusztor@monash.edu)
- Naotsugu Tsuchiya [naotsugu.tsuchiya@monash.edu](naotsugu.tsuchiya@monash.edu)
- Thomas Andrillon [thomas.andrillon@icm-institute.org](thomas.andrillon@icm-institute.org)
- Corresponding author: Athena Demertzi [a.demertzi@uliege.be](a.demertzi@uliege.be)

## Repository structure

All scripts necessary to replicate the main analysis are present in the main folder of the repository. Every analysis is provided as

- A Python script (`.py`) for running a single analysis configuration.
- A shell script (`.sh`) for running the analysis across all parameter combinations.
- A result generator (`.py`) to generate the plots.

The numbering of the `.sh` represents the order the analysis is presented in the manuscript. To see how to run individual analysis, please see below.

The `envs` folder provides all the `mamba` environments with the necessary dependencies to replicate our analysis. The `jobs` folder contained reproducibility logs from the parallelized execution of our analysis. The `stats` folder contains all statistical analysis. The `utils` folder contains helper functions. For each analysis (denoising, pattern extraction, gs), there is a separate helper file. Inside the `utils/lists` folder, you can fine all analysis parallelization.

## Analysis

1. `01_run_fmriprep_plus.sh`. fMRIPrep
2. `02_run_denoising.sh`. Parallel execute of `run_denoise.py`. Applies confound removal, bandpass filtering and ROI signal extraction
3. `03_run_all_gs.sh`. Parallel execute of `run_gs.py`. Extracts the global signal from the ROI signal estimated at the previous step. Corresponding statistical analysis is found in `stats/gs_stats.ipynb`.
4. `04_run_all_patterns.sh`. Parallel execute of `run_patterns.py`. Applies EMD and extracts time-varying functional connectivity.
5. `05_run_all_kmeans.sh`. Parallel execute of `run_kmeans.py`. Applies KMEANS clustering depending on the requested clustering distance.
6. `06_run_all_neurobehavioral_coupling.sh`. Parallel execute of `run_neurobehavioral_coupling.py`. Estimate the distance of the time-varying connectome to each of the generated clusters. Corresponding statistical analysis is found in `stats/coupling_stats.ipynb`.
7. `07_run_all_cca_df_creators.sh`. Parallel execute of `run_cca_df_creator.py`. Create a dataframe of pre-probe distance to clusters and pre-probe SW activity. Corresponding statistical analysis is found in `stats/cca_fit_stats.ipynb`.
8. The behavioral analysis can be found in `stats/behavioral.ipynb`.

### How to run a Single Analysis

Every analysis comes with a unique set of arguments in facilitate re-parametrization. To see analysis options please use:

```bash
mamba activate monash-env

python run_XXX.py --help
```

For example:

```bash
mamba activate monash-env

python run_patterns.py \
    --subject sub-205 \
    --parcel 100 \
    --gs no \
    --fit no
```

### Run All Configurations

```bash
mamba activate monash-env

bash run_all_patterns.sh
```

### Important

Before running any shell script (`.sh`), adjust the `NJOBS` variable at the top of the script to match the computational resources available on your system. Using more jobs than your hardware can support may result in excessive memory usage or reduced performance.

## Installation

The project relies on multiple Conda environments, each corresponding to a different stage of the analysis pipeline. Environment specification files are located in the `envs/` directory.

### Environment Mapping

| Environment File    | Associated Scripts                                                                                                                                                   |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fmriprep-env.yml`  | `01_run_fmriprep_plus.sh`                                                                                                                                            |
| `monash-env.yml`    | `02_run_denoising.sh`, `03_run_all_gs.sh`, `04_run_all_patterns.sh`, `07_run_all_cca_df_creators.sh`, `stats/run_all_coupling_stats.sh`, `stats/run_all_gs_stats.sh` |
| `pycluster-env.yml` | `05_run_all_kmeans.sh`, `06_run_all_neurobehavioral_coupling.sh`                                                                                                     |
| `cca-env.yml`       | `stats/run_all_cca_stats.sh`                                                                                                                                         |

### Creating an Environment

Create the required environment using the corresponding YAML file:

```bash
mamba env create -f envs/monash-env.yml
```

### Activating an Environment

```bash
mamba activate monash-env
```

Replace `monash-env.yml` and `monash-env` with the environment appropriate for the analysis you intend to run.


## License
The license of the code we built is specified in the Dataverse publication [https://doi.org/10.58119/ULG/4LEK9M](https://doi.org/10.58119/ULG/4LEK9M).

