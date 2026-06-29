# Systematic comparison of color representations between humans and deep neural networks

Analysis code for the paper:

> **Systematic comparison of color representations between humans and deep neural networks: towards predicting human color perception in a vast color space**

This repository reproduces our comparison of color representations between human color perception and a range of deep neural networks (DNNs). For each system we build a representational dissimilarity matrix (RDM) over a set of colors, visualize its structure with multidimensional scaling (MDS), and quantify human–model similarity with representational similarity analysis (RSA; Pearson correlation) and Gromov–Wasserstein optimal transport (GWOT) top-1 matching rate. Two color sets are used: the 93 PCCS colors and a dense 4096-color RGB grid.

## Setup

Create and activate the conda environment from `environment.yaml`:

```bash
conda env create -f environment.yaml
conda activate compare_color-rep
```

## Repository structure

```
acquiring_embeddings_from_human/   # Build the human (behavioral) color representation
acquiring_RGB_inputs/              # Build the raw RGB-input representations
acquiring_embeddings_from_DNNs/    # Extract layer-wise embeddings from DNNs
    CLIP_models/                   #   CLIP (open_clip) ViT-B/L/H
    Supervised_models/             #   Supervised (torchvision) ViT-B/L/H
compute_gwot/                      # RDM, MDS, RSA, and GWOT analysis
    gwot.py                        #   Core GWAnalyzer class used by the scripts below
data/                              # Raw inputs (hex color codes, human behavioral data)
results/                           # Model dictionaries consumed by the analysis
    model_dictionaries/            #   93 PCCS colors
    model_dictionaries_RGB4096/    #   4096 RGB colors
environment.yaml
```

Each acquisition script (steps 1–3) saves a "model dictionary" (a `.pickle`) into `results/model_dictionaries/` (93 colors) or `results/model_dictionaries_RGB4096/` (4096 colors). The analysis scripts (steps 4–5) load these dictionaries. All scripts resolve their paths relative to their own location, so they can be run from any working directory.

## Workflow

**1. Human representation.** Run the script in `acquiring_embeddings_from_human/` to build the human color representation from the behavioral data.

**2. RGB inputs.** Run the scripts in `acquiring_RGB_inputs/` to build the raw RGB-input representations.

**3. DNN embeddings.** Run the scripts in `acquiring_embeddings_from_DNNs/` (`CLIP_models/`, `Supervised_models/`) to extract layer-wise DNN embeddings.

- For the CLIP models, first run `create_monotone_images.py` / `create_monotone_images_RGB4096.py` to generate the solid-color input images that the `dict_CLIP_*` scripts read.
- The MAE (self-supervised) embeddings are already provided under `results/model_dictionaries/`. To regenerate them yourself, use the official MAE repository: <https://github.com/facebookresearch/mae>

**4. RDMs and MDS visualization.** Run the `visualize_*` scripts in `compute_gwot/` to compute each representation's RDM and visualize it with MDS.

**5. Quantitative analysis.** Run the `PCCS93_*` scripts in `compute_gwot/` to compute, for the 93-color representations, the Pearson correlation (RSA) and the non-entropic GWOT top-1 matching rate between humans and models.

- For the 4096-color representations, non-entropic GWOT does not converge. Use entropic GWOT via GWTune instead: <https://github.com/oizumi-lab/GWTune>

## Citation

If you use this code, please cite:

> Systematic comparison of color representations between humans and deep neural networks: towards predicting human color perception in a vast color space.

(Full bibliographic details will be added upon publication.)
