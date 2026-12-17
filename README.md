# White Cell Segmentation

An OpenCV experiment for finding cell contours in stained blood-smear images and highlighting likely white blood cells with fuzzy color features.

## Pipeline

1. Convert the image to grayscale and normalize local contrast with CLAHE.
2. Create a foreground proposal with Otsu thresholding and smooth the binary mask with a 5×5 median filter.
3. Treat connected foreground components as seeds and use marker-controlled watershed within a local search region to form object masks.
4. Measure each segmented object's blue-dominant pixel fraction, CIELAB chroma, and HSV saturation fraction.
5. Combine those measurements with two fuzzy rules to score likely white cells.

The fuzzy ranges are exploratory. The reported candidate counts are not accuracy scores; the project does not yet have ground-truth cell labels.

## Sample results

The current six-image run produced 567 segmented objects and 55 fuzzy candidates. The candidate overlays are shown in green; other segmented objects are outlined in orange.

![Fuzzy prediction overlays for all six images](assets/all_images_prediction_overlays.png)

![Otsu and watershed segmentation diagnostics](assets/all_images_segmentation_debug.png)

## Run the final script

The script uses the bundled `image2.png` and opens diagnostic plots and OpenCV windows.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python white_cell_segmentation.py
```

## Explore how the features were selected

Open the notebooks in `notebooks/` from this repository. The path setup works when the notebook kernel starts either at the repository root or in the `notebooks` folder.

- `object_color_feature_investigation.ipynb` explores saturation and RGB color features.
- `lab_object_color_feature_investigation.ipynb` investigates CIELAB chroma.
- `rgb_blue_violet_feature_investigation.ipynb` evaluates blue and violet pixel features.
- `fuzzy_white_cell_experiment.ipynb` applies the watershed masks and fuzzy rules to all six images.

Notebook outputs are included to show the analyses. Rerunning the fuzzy notebook writes its plots and CSVs to `fuzzy_white_cell_debug_results/`, which is ignored by Git.

## Repository contents

- `white_cell_segmentation.py`: final interactive segmentation and fuzzy-scoring script.
- `image1.png`–`image6.png`: sample images used by the script and notebooks.
- `notebooks/`: feature investigations and the final fuzzy experiment.
- `assets/`: selected overlays and segmentation diagnostics for this README/portfolio.
- `results/`: feature tables exported from the investigation notebooks.

Before publishing, confirm that you have permission to redistribute the sample images and include any required source attribution.
