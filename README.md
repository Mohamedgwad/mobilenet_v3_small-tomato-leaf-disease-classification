# Tomato Leaf Disease Classification using MobileNetV3

This repository contains a PyTorch-based image classification project for detecting tomato leaf diseases using a lightweight MobileNetV3-Small architecture. The core focus of this project is not just training a model, but rigorously evaluating its real-world viability through cross-dataset validation. 

A critical component of this research involved training the model on controlled, lab-captured data and evaluating it against real-world field data. This cross-validation was specifically designed to demonstrate the domain shift (data leakage) problem—proving that models trained solely on lab data often fail to generalize to actual field conditions.

## Datasets

> **Note:** The datasets used in this project are **not included** directly in this repository to save space. 

To run the code locally, please obtain the datasets from the following sources and place them in the appropriate root directories. We evaluated the model across multiple dataset versions, primarily focusing on these three:

1. **PlantDisease Dataset (Lab Data)**
   - **Source:** [Kaggle - PlantDisease](https://www.kaggle.com/datasets/emmarex/plantdisease)
   - **Description:** A publicly available, standard dataset containing images of plant leaves captured under controlled laboratory conditions (commonly known as the PlantVillage dataset).

2. **Mixed Field & Lab Dataset (Custom)**
   - **Source:** [Kaggle - ana-m5dtesh-ketchap](https://www.kaggle.com/datasets/mohamedgwad/ana-m5dtesh-ketchap)
   - **Description:** A custom, carefully curated dataset collected by the author. It contains a robust mix of both laboratory-captured and real-world field images to help bridge the domain gap during training.

3. **AgriSense LeakProof Split (Field Data)**
   - **Source:** Available upon request.
   - **Description:** A proprietary dataset collected by the project team. It consists entirely of field-captured images (tomatoes cropped directly from natural field environments). This dataset was strictly used as an unseen test set to prove the generalization failure of lab-trained models. *Please send an email to request access to this dataset.*

## Included Notebooks

This repository focuses on the core analysis, model training, and performance evaluation. The following key Jupyter Notebooks are included:

1. **`model.ipynb`**
   - Contains the main training pipeline for the image classification model.
   - Handles dataset loading (supporting both manual splits and pre-split folders).
   - Initializes and fine-tunes the `MobileNetV3-Small` architecture.
   - Features PyTorch Automatic Mixed Precision (AMP) for faster training, an AdamW optimizer, and Cosine Annealing learning rate scheduling.

2. **`cross_test_plantvillage_on_leakproved.ipynb`**
   - An evaluation notebook that tests the cross-dataset generalization of the model.
   - Evaluates the model trained on the lab-based *PlantVillage* dataset against the unseen *AgriSense field* dataset.
   - Demonstrates the lack of generalization and highlights the domain shift problem. Manages class index mapping to evaluate accuracy specifically on overlapping classes (e.g., Late Blight and Healthy).

3. **`acc.ipynb`**
   - A dedicated evaluation notebook for calculating and visualizing model performance.
   - Generates Training and Validation Loss/Accuracy curves.
   - Computes detailed Confusion Matrices and Classification Reports to analyze the performance of the model on the test set.

*(Note: Other utility scripts and miscellaneous files have been intentionally omitted from this repository to keep the focus on the primary notebooks and their results.)*

## Results

The `results/` directory is included in this repository and contains the evaluation outputs generated from the notebooks. It typically includes:

- **`accuracy_log.txt`**: A log file tracking the final Training, Validation, and Test accuracies across multiple experimental runs, including the cross-dataset tests showing the performance drop on field data.
- **Training Curves (`loss_accuracy_curves.png`)**: Visualizations of the loss and accuracy metrics over the training epochs.
- **Confusion Matrices (`confusion_matrix.png`)**: Heatmaps illustrating the classification success and misclassification patterns on the unseen test sets.

## Getting Started

1. Clone this repository.
2. Download the datasets using the links and instructions provided above.
3. Extract the data into the root directory as expected by the notebooks.
4. Install the necessary dependencies (e.g., `pip install -r requirements.txt`).
5. Open and execute the notebooks to reproduce the training and evaluation results.