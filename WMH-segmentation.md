## Introduction
White Matter hyperintensities (WMHs) are abnormalities in the brain's white matter that are usually detected on FLAIR MRI images. They represent markers of cerebral small vessel disease. They appear mostly in aging populations and are linked with vascular risk factors, adverse cognitive outcomes, and dementia.

This wiki explains how to use an automated WMH segmentation pipeline developed by Dr. Mahsa Dadar (see [Dadar et al., 2017a](https://doi.org/10.1109/tmi.2017.2693978); [Dadar et al., 2017b](https://doi.org/10.1016/j.neuroimage.2017.06.009); and many others)

One strength of this pipeline is that it can use any combination of T1w, T2w, and FLAIR inputs (i.e., even if FLAIR is the optimal modality for WMH segmentation, you can still use the pipeline to segment WMHs with only T1w and/or T2w, although with reduced sensitivity).

However, this wiki is made for using T1w and T2w as inputs and not FLAIR, but the code can be easily adapted to include FLAIR.

Of note, the code works with the ADNI template as opposed to the ICBM template. If you have non-AD subjects, the code would have to be adapted to work with the ICBM template.

## Dependencies
The WMH segmentation code requires:
* Python 2.7.15
* numpy 1.10.4
* scikit-learn 0.17
* pyezminc

The preprocessing also requires
* minc-toolkit 1.9.17
* minc-toolkit-extras 1.9.17
* minc-stuffs 0.1.24
* iterativeN3.sh (https://github.com/CoBrALab/iterativeN3)

It is recommended to work in a virtual environment.
On Niagara, a virtual environment can be created and all dependencies installed/loaded with the following code (specify /path/to/your/WMH/segmentation/directory)
```
# Load python modules
module load python/2.7.15

# Create and activate virtual environment
cd ~/.virtualenvs
virtualenv --system-site-packages ~/.virtualenvs/WMH_env
source ~/.virtualenvs/WMH_env/bin/activate

# Install the right versions of python packages
pip install --upgrade numpy
pip install --upgrade scikit-learn==0.17

# Download and install pyezminc
git clone https://github.com/BIC-MNI/pyezminc/
cd pyezminc
 ~/.virtualenvs/WMH_env/WMH_env/bin/python setup.py install
cd /path/to/your/WMH/segmentation/directory

# Download and install iterativeN3.sh
git clone https://github.com/CoBrALab/iterativeN3

# Load cobralab module
module load cobralab
```
To use the ADNI template with the iterativeN3.sh script (which is needed), the iterativeN3.sh needs to be slightly modified. More specifically, comment lines 17 to 21 (KEEP LINE 22), and uncomment lines 11-15, as follows:
```
#!/bin/bash

set -euo pipefail
set -x

BEASTLIBRARY_DIR="${QUARANTINE_PATH}/resources/BEaST_libraries/combined"
RESAMPLEMODEL="${QUARANTINE_PATH}/resources/mni_icbm152_nlin_sym_09c_minc2/mni_icbm152_t1_tal_nlin_sym_09c.mnc"
RESAMPLEMASK="${QUARANTINE_PATH}/resources/mni_icbm152_nlin_sym_09c_minc2/mni_icbm152_t1_tal_nlin_sym_09c_mask.mnc"

# ADNI Model
REGISTRATIONMODEL="${QUARANTINE_PATH}/resources/adni_model_3d_v2/model_t1w.mnc"
REGISTRATIONMODELMASK="${QUARANTINE_PATH}/resources/adni_model_3d_v2/model_t1w_mask.mnc"
WMPRIOR="${QUARANTINE_PATH}/resources/adni_model_3d_v2/wm.mnc"
GMPRIOR="${QUARANTINE_PATH}/resources/adni_model_3d_v2/gm.mnc"
CSFPRIOR="${QUARANTINE_PATH}/resources/adni_model_3d_v2/csf.mnc"

# REGISTRATIONMODEL="${QUARANTINE_PATH}/resources/mni_icbm152_nlin_sym_09c_minc2/mni_icbm152_t1_tal_nlin_sym_09c.mnc"
# REGISTRATIONMODELMASK="${QUARANTINE_PATH}/resources/mni_icbm152_nlin_sym_09c_minc2/mni_icbm152_t1_tal_nlin_sym_09c_mask.mnc"
# WMPRIOR="${QUARANTINE_PATH}/resources/mni_icbm152_nlin_sym_09c_minc2/mni_icbm152_wm_tal_nlin_sym_09c.mnc"
# GMPRIOR="${QUARANTINE_PATH}/resources/mni_icbm152_nlin_sym_09c_minc2/mni_icbm152_gm_tal_nlin_sym_09c.mnc"
# CSFPRIOR="${QUARANTINE_PATH}/resources/mni_icbm152_nlin_sym_09c_minc2/mni_icbm152_csf_tal_nlin_sym_09c.mnc"
DEEPGMPRIOR=""
```

## Inputs
Create the following directory structure:
```
mkdir Preprocessed
mkdir T1
mkdir T2
mkdir FLAIR
mkdir Trained_Classifiers
mkdir WMH_mask_native
```
Populate the folders with the following files:
* T1: raw T1w scans in minc format with with the pattern ID_t1.mnc
* T2: raw T2w scans in minc format with with the pattern ID_t2.mnc
* FLAIR: raw FLAIR scans in minc format with with the pattern ID_FLAIR.mnc
* Trained Classifiers: previously-trained classifiers from this [dropbox](https://www.dropbox.com/sh/zbbqjjo1ilzuun2/AABWN17N2fyzi8p3aSfiA0fEa?dl=0&preview=Trained_Classifiers.zip)

## Preprocessing
This custom preprocessing script does 1) bias-field correction of the T1w with the iterative N3 script (includes brain mask extraction with BeAST), 2) denoising, 3) intensity normalization between 0-100, 4) rigid registration of other modalities to optimal modality (see below) with ANTs, 5) linear+non-linear registration of optimal modality to ADNI template with ANTs, 6) generates csv used as input for the WMH segmentation pipeline.

The optimal modality is the one with the best contrast for WMHs (FLAIR > T2w > T1w)

It is recommended to save this code as a script, then call the script from bash with the ID as an argument (e.g., ./WMH_preprocessing.sh ID)
```
ID=$1

# iterativeN3 processing for T1w (to ADNI template)
./iterativeN3/iterativeN3.sh ./T1/$(basename $ID)_t1.mnc ./Preprocessed/$(basename $ID)_t1_itN3.mnc

# Additional denoising for T1w
minc_anlm --mt 1 --beta 0.7 --clobber ./Preprocessed/$(basename $ID)_t1_itN3.mnc ./Preprocessed/$(basename $ID)_t1_itN3.NLM.mnc

# Intensity normalization (1-100) for T1w
mincnorm -short -noclamp -clobber -mask ./Preprocessed/$(basename $ID)_t1_itN3.mask.mnc -out_floor 0 -out_ceil 100 ./Preprocessed/$(basename $ID)_t1_itN3.NLM.mnc ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.mnc

# Register T1w to ADNI template
antsRegistration_affine_SyN.sh --mask-extract --clobber --moving-mask ./Preprocessed/$(basename $ID)_t1_itN3.mask.mnc --fixed-mask /project/m/mchakrav/quarantine/resources/adni_model_3d_v2/model_t1w_mask.mnc --resampled-output ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.ADNI.RSL.mnc ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.mnc /project/m/mchakrav/quarantine/resources/adni_model_3d_v2/model_t1w.mnc ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.ADNI.

# Register raw T2w to preprocessed T1w
antsRegistration_affine_SyN.sh --clobber --linear-type rigid --close --skip-nonlinear ./T2/$(basename $ID)_t2.mnc ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.mnc ./Preprocessed/$(basename $ID)_t2.linregT1. --resampled-output ./Preprocessed/$(basename $ID)_t2.linregT1.RSL.mnc

# Get inverse of linear transformation from T1w to ADNI
xfminvert -clobber ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.ADNI0_GenericAffine.xfm ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.ADNI0_GenericAffine_inverse.xfm

# Denoising for T2w
minc_anlm --mt 1 --beta 0.7 --clobber ./Preprocessed/$(basename $ID)_t2.linregT1.RSL.mnc ./Preprocessed/$(basename $ID)_t2.linregT1.RSL.NLM.mnc

# N3 bias field correction for T2w
nu_correct -iter 200 -distance 50 -clobber ./Preprocessed/$(basename $ID)_t2.linregT1.RSL.NLM.mnc ./Preprocessed/$(basename $ID)_t2.linregT1.RSL.NLM.N3.mnc -mask ./Preprocessed/$(basename $ID)_t1_itN3.mask.mnc

# Intensity normalization (1-100) for T2w
mincnorm -short -clamp -clobber -mask ./Preprocessed/$(basename $ID)_t1_itN3.mask.mnc -out_floor 0 -out_ceil 100 ./Preprocessed/$(basename $ID)_t2.linregT1.RSL.NLM.N3.mnc ./Preprocessed/$(basename $ID)_t2.linregT1.RSL.NLM.N3.NORM.mnc

# Concatenate transforms to get T1w to ADNI
xfmconcat -clobber ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.ADNI0_GenericAffine_inverse.xfm ./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.ADNI1_inverse_NL.xfm ./Preprocessed/$(basename $ID)_t1_to_ADNI.xfm

# Make csv for WMH segmentation alg input
echo "Subjects,T1s,Masks,XFMs,T2s" > ./Preprocessed/$(basename $ID)_Preprocessed.csv
echo "$(basename $ID),./Preprocessed/$(basename $ID)_t1_itN3.NLM.NORM.mnc,./Preprocessed/$(basename $ID)_t1_itN3.mask.mnc,./Preprocessed/$(basename $ID)_t1_to_ADNI.xfm,./Preprocessed/$(basename $ID)_t2.linregT1.RSL.NLM.N3.NORM.mnc" >> ./Preprocessed/$(basename $ID)_Preprocessed.csv
```

## WMH segmentation
You can download the pipeline code from the [dropbox](https://www.dropbox.com/sh/zbbqjjo1ilzuun2/AABWN17N2fyzi8p3aSfiA0fEa?dl=0&preview=WMHSP.py).
Then, simply run this line (adapt the path to the ADNI template brain mask if not on Niagara).
```
python ./WMHSP_mod.py -c RF -i ./Preprocessed/ID_Preprocessed.csv -d N -m /project/m/mchakrav/quarantine/resources/adni_model_3d_v2/model_t1w_mask.mnc -f 10 -o ./WMH_mask_native/ -t ./Preprocessed/ -e PT -n ./Preprocessed/ID_Preprocessed.csv -p ./Trained_Classifiers/
```


