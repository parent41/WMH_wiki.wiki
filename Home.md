## Introduction
White Matter hyperintensities (WMHs) are abnormalities in the brain's white matter that are usually detected on FLAIR MRI images. They represent markers of cerebral small vessel disease. They appear mostly in aging populations and are linked with vascular risk factors, adverse cognitive outcomes, and dementia.

This wiki explains how to use an automated WMH segmentation pipeline developed by Dr. Mahsa Dadar (see [Dadar et al., 2017a](https://doi.org/10.1109/tmi.2017.2693978); [Dadar et al., 2017b](https://doi.org/10.1016/j.neuroimage.2017.06.009); and many others)

One strength of this pipeline is that it can use any combination of T1w, T2w, and FLAIR inputs (i.e., even if FLAIR is the optimal modality for WMH segmentation, you can still use the pipeline to segment WMHs with only T1w and/or T2w, although with reduced sensitivity)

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

I would recommend working in a virtual environment.
On Niagara, you can create a virtual environment and install/load all dependencies with the following code
```
# Load modules
module load python/2.7.15
module load cobralab/2019b

# Create and activate virtual environment
cd ~/.virtualenvs
virtualenv --system-site-packages ~/.virtualenvs/WMH_env
source ~/.virtualenvs/WMH_env/bin/activate

# Install the right versions of python packages
pip install --upgrade numpy==1.10.4
pip install --upgrade scikit-learn==0.17

# Download and install pyezminc
git clone https://github.com/BIC-MNI/pyezminc/blob/master/setup.py
cd pyezminc
 ~/.virtualenvs/WMH_env/WMH_env/bin/python setup.py install

# Download and install iterativeN3.sh
git clone https://github.com/CoBrALab/iterativeN3
```

## Preprocessing

Create directory structure (change name_of_your_main_folder with whatever you want)
```
mkdir name_of_your_main_folder
cd name_of_your_main_folder

```