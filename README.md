# Brain Tumor MRI Classification: Classical Image Processing vs. a Fine-Tuned CNN

Final project for **CII4F3 Digital Image Processing (Pengolahan Citra Digital)**, by Gevin Latifan.

The project classifies 2-D brain MRI slices into four classes (**glioma, meningioma, pituitary tumor, no tumor**) along two tracks that share one pre-processing stage:

- **Classical DIP track:** Gaussian / median filtering, histogram equalization, CLAHE and contrast stretching, Otsu segmentation with morphology, handcrafted features (GLCM, LBP, intensity statistics, Hu moments and region shape, HOG), and a grid-searched SVM, Random Forest or k-NN.
- **Deep learning track (state of the art):** an ImageNet-pretrained **EfficientNet-B0** fine-tuned end to end, with **Grad-CAM** explanations.

Both are wrapped in a **Streamlit web app** that shows every processing stage and both predictions.

![App screenshot](figures/app_screenshot.png)

## Results

Held-out test set of 1,431 images (after removing duplicates within and across the train/test split). Precision, recall and F1 are macro-averaged.

| Method | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| k-NN + handcrafted features | 0.827 | 0.820 | 0.825 | 0.816 |
| Random Forest + handcrafted features | 0.830 | 0.827 | 0.830 | 0.819 |
| SVM (RBF) + handcrafted features | 0.861 | 0.865 | 0.863 | 0.853 |
| EfficientNet-B0 features + SVM (hybrid) | 0.953 | 0.952 | 0.955 | 0.951 |
| **EfficientNet-B0, fine-tuned** | **0.955** | **0.954** | **0.956** | **0.952** |

Key findings:

- The **median filter** restores salt-and-pepper noise far better than the Gaussian filter (+15.7 dB vs. +8.1 dB PSNR), but on the real, fairly clean slices it **lowers** classification F1 by 1.6 points; contrast enhancement has no measurable effect.
- **Texture features (LBP, GLCM)** carry most of the information; HOG adds nothing on top of them.
- **Glioma** is the hardest class for both approaches (recall 0.615 for the SVM, 0.839 for the CNN), mostly confused with meningioma.

| Confusion matrices (SVM left, CNN right) | Grad-CAM (top: correct, bottom: errors) |
| --- | --- |
| ![Confusion matrices](figures/confusion_matrices.png) | ![Grad-CAM](figures/gradcam.png) |

## Repository structure

```
├── MRI_Tumor_Classification.ipynb   # all experiments (run in Google Colab)
├── mri_pipeline.py                  # shared pre-processing + feature extraction
├── app.py                           # Streamlit web application
├── requirements.txt                 # packages for the app
├── models/                          # trained models used by the app
│   ├── classical.joblib             #   best classical pipeline (SVM)
│   ├── cnn.pt                       #   fine-tuned EfficientNet-B0 weights
│   └── cnn_config.json              #   pre-processing used by the CNN
├── results/                         # CSV tables behind the report
├── figures/                         # figures used in the report and slides
└── docs/                            # final report (PDF)
```

## Running the experiments

1. Open `MRI_Tumor_Classification.ipynb` in [Google Colab](https://colab.research.google.com/) (*File → Upload notebook*, or *File → Open notebook → GitHub* and paste this repository's URL).
2. *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*.
3. The dataset downloads automatically with `kagglehub`. Progress is saved to Google Drive (`MyDrive/mri_project`), so after a disconnect *Run all* resumes from the cached steps.

Speed settings are at the top of the notebook: `N_PER_CLASS` (training images per class for the classical pipeline, default 400), `CV_FOLDS`, `CNN_EPOCHS` (default 10) and `RUN_OPTIONAL` (second CNN run + hybrid model). The full run takes about 45–60 minutes on a free Colab T4.

## Running the web app

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Upload any image from the dataset's `Testing/` folder. The sidebar lets you change the pre-processing and add synthetic noise to see the filters at work.

If loading `models/classical.joblib` fails with a version error, install the scikit-learn version the model was trained with (check `import sklearn; sklearn.__version__` in Colab).

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar (Kaggle), combining the Figshare, SARTAJ and Br35H datasets. The dataset is not included in this repository; the notebook downloads it.

## Report

The full write-up (methods, ablations, error analysis, references) is in [`docs/`](docs/).

## Disclaimer

This is a course project for educational purposes. It is not a medical device and must not be used for diagnosis.
