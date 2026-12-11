# Deep Learning Lab: Diabetic Retinopathy Detection & Human Activity Recognition

Two end-to-end deep learning projects built in the **Deep Learning Lab at the University of Stuttgart (Winter 2024/25)**:

| Project | Task | Data | Model | Test accuracy |
|---|---|---|---|---|
| [Diabetic Retinopathy Detection](#1-diabetic-retinopathy-detection) | Binary image classification (referable vs. non-referable DR) | IDRiD fundus images | Custom CNN, VGG16 transfer learning | **84.47%** |
| [Human Activity Recognition](#2-human-activity-recognition) | Sequence classification of activities from inertial sensors | HAPT (smartphone accelerometer + gyroscope) | Custom LSTM | **94%** |

**Tech stack:** Python · TensorFlow / Keras · Weights & Biases · Slurm (GPU cluster) · Grad-CAM · scikit-learn metrics

> Team project by **Sampathkumar Itagi** and **Sowmya Krishna**.

<p align="center">
  <img src="diabetic_retinopathy/results/grad_cam_image.jpg" width="420" alt="Grad-CAM heatmap on a retinal fundus image">
  &nbsp;&nbsp;
  <img src="human_activity_recognition/results/sequence_plot.jpg" width="420" alt="Predicted vs. true activity sequence">
</p>
<p align="center"><em>Left: Grad-CAM shows where the DR model looks. Right: LSTM activity predictions compared with the true labels over time.</em></p>

---

## Table of Contents
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [1. Diabetic Retinopathy Detection](#1-diabetic-retinopathy-detection)
- [2. Human Activity Recognition](#2-human-activity-recognition)
- [My contributions](#my-contributions)
- [Acknowledgements](#acknowledgements)

---

## Repository structure

```
.
├── diabetic_retinopathy/          # DR detection: input pipeline, models, training, evaluation
│   ├── main.py
│   ├── batch.sh                   # Slurm job script
│   └── results/                   # Confusion matrix, ROC curve, Grad-CAM, reports
├── human_activity_recognition/    # HAR: windowing pipeline, LSTM model, training, evaluation
│   ├── main.py
│   ├── batch.sh
│   └── results/                   # Confusion matrix, sequence plots, reports
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/SAMPATHKUMAR12/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

**Datasets** are not included in this repository. Download them separately:
- **IDRiD**: [Indian Diabetic Retinopathy Image Dataset](https://idrid.grand-challenge.org/)
- **HAPT**: [Smartphone-Based Recognition of Human Activities and Postural Transitions (UCI)](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions)

Then set the dataset path in the project's config before training.

**Experiment tracking (optional):** Training metrics can be logged to [Weights & Biases](https://wandb.ai). Pass your own key with `--wandb_key=<YOUR_KEY>`. Without it, training runs without W&B logging.

---

## 1. Diabetic Retinopathy Detection

Classifies retinal fundus images as **referable (1)** or **non-referable (0)** diabetic retinopathy. A custom CNN was built from scratch and compared with a **VGG16 transfer-learning** model. **Grad-CAM** was used to show which retinal regions drive each prediction.

### Training

```bash
cd diabetic_retinopathy

# Custom CNN (default)
python main.py                                   # interactive
sbatch batch.sh                                  # Slurm batch job

# With explicit arguments and W&B logging
python main.py --model_type=custom --train=True --wandb_key=<YOUR_KEY>

# VGG16 transfer learning
sbatch batch.sh --model_type=vgg16

# Resume an interrupted run from its last checkpoint
sbatch batch.sh --model_id=<path/to/experiment_folder>
```

Checkpoints are saved during training so runs can be evaluated or resumed later.

### Evaluation

```bash
sbatch batch.sh --train=False --checkpoint=<path/to/checkpoint_dir>
```

### Results

**Best test accuracy: 84.47%**

<table>
  <tr>
    <th>Confusion matrix</th>
    <th>ROC curve</th>
  </tr>
  <tr>
    <td><img src="diabetic_retinopathy/results/confusion_matrix.png" width="400" alt="DR confusion matrix"></td>
    <td><img src="diabetic_retinopathy/results/roc_curve.png" width="400" alt="DR ROC curve"></td>
  </tr>
</table>

**Grad-CAM:** the regions of the fundus image the model focuses on when it makes a prediction:

<p align="center">
  <img src="diabetic_retinopathy/results/grad_cam_image.jpg" width="600" alt="Grad-CAM visualization">
</p>

**Classification report:**

<p align="center">
  <img src="diabetic_retinopathy/results/classification_report.png" width="500" alt="DR classification report">
</p>

---

## 2. Human Activity Recognition

Predicts human activities and postural transitions (walking, sitting, standing, lying, stairs, and so on) from smartphone **accelerometer and gyroscope** signals in the HAPT dataset. The signals are split into sliding windows and classified with a custom **LSTM** network.

### Training

```bash
cd human_activity_recognition

# LSTM model (default)
python main.py                                   # interactive
sbatch batch.sh                                  # Slurm batch job

# With W&B logging
python main.py --train=True --wandb_key=<YOUR_KEY>
```

### Evaluation

```bash
sbatch batch.sh --train=False --checkpoint=<path/to/checkpoint_dir>
```

### Results

**Best test accuracy: 94%**

<table>
  <tr>
    <th>Confusion matrix</th>
    <th>Predicted vs. true activity sequence</th>
  </tr>
  <tr>
    <td><img src="human_activity_recognition/results/confusion_matrix.png" width="400" alt="HAR confusion matrix"></td>
    <td><img src="human_activity_recognition/results/sequence_plot.jpg" width="400" alt="HAR sequence plot"></td>
  </tr>
</table>

**Classification report:**

<p align="center">
  <img src="human_activity_recognition/results/classification_report.png" width="500" alt="HAR classification report">
</p>

---

## My contributions

<!-- Edit this list so it matches what you actually did -->
- Built the data input pipelines (preprocessing, augmentation, windowing of sensor signals)
- Implemented and trained the custom CNN and LSTM models, plus the VGG16 transfer-learning setup
- Set up training and evaluation on the university GPU cluster with Slurm batch jobs, including checkpointing and resuming
- Integrated Weights & Biases for experiment tracking and hyperparameter tuning
- Produced the evaluation: confusion matrices, ROC curves, Grad-CAM visualizations

## Acknowledgements

- Deep Learning Lab, Institute of Signal Processing and System Theory (ISS), University of Stuttgart
- [IDRiD](https://idrid.grand-challenge.org/) dataset (CC BY 4.0) and [HAPT](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions) dataset authors
