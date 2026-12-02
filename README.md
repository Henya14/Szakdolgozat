# Heart Localization on Heterogeneous MRI Data with Deep Learning

Bachelor's thesis project (Budapest University of Technology and Economics, 2021).

Deep learning models that find the heart on cardiac MRI images, and techniques that keep them
accurate when the images come from a **different scanner or dataset**. The goal was to adapt
a model to new data with as little newly labelled data and retraining as possible.

> 📄 **Thesis:** [English](<docs/Bachelor Thesis (EN) - Processing Heterogeneous MRI Data with Deep Learning.pdf>) ·
> [Hungarian (original)](<docs/Bachelor Thesis (HU) - Heterogen MRI adatok feldolgozasa melytanulassal.pdf>)
>
> The English version is a translation of the original Hungarian thesis. Its LaTeX source is in
> [`docs/thesis_en.tex`](docs/thesis_en.tex).

## Results

- **Above 85% IoU accuracy** on the source dataset (STACOM 2019) after data cleaning.
- **About 81–85% on a second dataset** (MICCAI 2017) after retraining with fewer than 200
  newly selected images.
- Active learning picks the images to label: **Query by Committee** reached 84.9% on the target
  dataset with only 120 new images.

## What's inside

- **Data preparation:** about 3,000 bounding boxes drawn by hand with a custom tkinter tool,
  stored as JSON, and loaded lazily with PyTorch datasets.
- **Models (PyTorch):**
  - a VGG-16-style network, later extended with batch normalization and dropout;
  - a 34-layer ResNet adapted for single-object localization.
- **Data analysis:** bounding box distributions in Pascal VOC, COCO and YOLO formats, pixel
  intensity analysis, histogram equalization, and rebalancing the train/dev/test split.
- **Augmentation** with albumentations, including bounding-box-safe cropping.
- **Transfer and active learning:**
  - loss-based image selection;
  - iterative transfer learning with layer freezing;
  - Query by Committee;
  - Kullback–Leibler-divergence-based image selection.

## Code overview

| File | Purpose |
|---|---|
| `Main.py` | Training and evaluation entry point |
| `vgg_custom.py`, `vgg_convolutional_module.py`, `vgg_fc_module.py` | VGG-based model |
| `resnet_custom.py`, `resnet_modules.py` | ResNet-based model |
| `mri_dataset.py`, `datasources.py`, `dataset_initialisers.py` | Datasets, splits, active-learning ordering |
| `bounding_box_utils.py`, `bounding_box_converters.py` | IoU and conversions between bounding box formats |
| `bounding_box_drawer.py` | GUI for drawing the bounding boxes |
| `normalisers.py`, `data_analyzer.py`, `plot_drawer.py` | Normalization, data analysis, plots |
| `results/` | Training logs of the experiments |

## Tech stack

Python, PyTorch, NumPy, SciPy, albumentations, Matplotlib, tkinter

## Datasets

- [ACDC – MICCAI 2017](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html)
- [LVQuan – MICCAI 2019 / STACOM 2019](https://lvquan19.github.io/)

The datasets are not included in this repository.
