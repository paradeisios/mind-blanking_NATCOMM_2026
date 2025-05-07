# mb_monash

## Before running

Please make sure to alter path of folders in scripts. Files are to be run according to the numbering in their names.

## Current steps

### Convert data to bids

For [bids-validator](https://bids-standard.github.io/bids-validator/) to work, extra steps are:

1. Inclusion of readme file
2. Inclusion of `participants.tsv`
3. Inclusion of name in every `*bold.json` file

Scipt to run:
`0.dcm2nifti.py`

### Preprocess data with fmriprep

**CAUTION**

This scipt does not smooth / scale

To run fmriprep, please:

1. [Install docker on your machine](https://docs.docker.com/get-docker/)
2. Check docker is working by using following command in terminal :
   `$ docker run --rm hello-world`
3. Create a conda environment and install fmriprep:

```
conda create -n fmriprep_env python=3.10
conda activate fmriprep_env
python -m pip install --user --upgrade fmriprep-docker
```

4. POTENTIAL. Given your linux distro, you might need to add the following to `.bashrc` or `.zshrc`
   `export PATH="/home/NAME_OF_USER/.local/bin:$PATH"`

Scipt to run: `1.run_fmriprep.sh`

### To be added

do parallel 5.
move kmeans to 6
plot kmeans
add correct labels for classification
add subjects to group
