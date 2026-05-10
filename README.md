# Intelligent Predictive Maintenance System (IPMS)

A Hybrid Multi-Path Deep Learning Framework with Explainable AI for Remaining Useful Life (RUL) Prediction using the NASA N-CMAPSS turbofan engine dataset.

## Overview

The Intelligent Predictive Maintenance System (IPMS) is a deep learning–based predictive maintenance framework designed to estimate the Remaining Useful Life (RUL) of turbofan engines using multivariate sensor data.

The system combines:

* Transformer-based temporal sequence learning
* Autoencoder-based anomaly detection
* Statistical degradation feature extraction
* Adaptive gated fusion
* SHAP explainability
* Interactive Streamlit dashboard
The goal is to improve maintenance planning, reduce unexpected failures, and provide interpretable AI-driven engine health predictions.


## Key Features

* Hybrid multi-path deep learning architecture
* Transformer encoder for temporal degradation learning
* Autoencoder anomaly detection pathway
* Statistical feature extraction pathway
* Adaptive gated fusion mechanism
* SHAP-based explainable AI
* Real-time RUL monitoring dashboard
* Manual sensor simulation interface
* Interactive visual analytics
* NASA S-Score optimized evaluation


# System Architecture

The proposed IPMS framework contains three complementary learning pathways:

| Pathway                       | Purpose                                                              |
| ----------------------------- | -------------------------------------------------------------------- |
| Transformer Encoder           | Learns long-range temporal dependencies from engine sensor sequences |
| Autoencoder Anomaly Detector  | Detects abnormal engine behaviour using reconstruction error         |
| Statistical Feature Extractor | Captures interpretable degradation statistics                        |
| Adaptive Fusion Network       | Dynamically combines all pathway outputs                             |


# Technical Specifications

## Transformer Pathway

| Specification          | Value                           |
| ---------------------- | ------------------------------- |
| Input Window Size      | 50 timesteps                    |
| Input Features         | 36 (18 raw + 18 delta features) |
| Transformer Layers     | 6                               |
| Attention Heads        | 8                               |
| Embedding Dimension    | 256                             |
| Feed Forward Dimension | 1024                            |
| Positional Encoding    | Sinusoidal                      |
| Pooling Method         | Multi-Head Attention Pooling    |
| Regularization         | Dropout + Stochastic Depth      |


## Anomaly Detection Pathway

| Specification  | Value                       |
| -------------- | --------------------------- |
| Model Type     | Convolutional Autoencoder   |
| Training Data  | Healthy engine windows only |
| Output         | Reconstruction Error Score  |
| Embedding Size | 64 dimensions               |

## Statistical Feature Pathway

### Features Extracted
* Mean
* Standard Deviation
* Minimum
* Maximum
* Range
* Skewness
* Kurtosis
* Trend

| Specification              | Value          |
| -------------------------- | -------------- |
| Sensors                    | 18             |
| Features per Sensor        | 8              |
| Total Statistical Features | 288            |
| Embedding Size             | 128 dimensions |


## Fusion & Regression

| Specification        | Value                            |
| -------------------- | -------------------------------- |
| Fusion Strategy      | Adaptive Sigmoid Gating          |
| Residual Connections | Yes                              |
| Normalization        | LayerNorm                        |
| Output               | Remaining Useful Life Prediction |


# Dataset
## NASA N-CMAPSS Dataset

The project uses the NASA N-CMAPSS turbofan engine degradation simulation dataset.

### Sub-Datasets Used

| Dataset | Description                    |
| ------- | ------------------------------ |
| DS01    | Single HPC Fault               |
| DS02    | Different Operating Conditions |
| DS03    | Dual Concurrent Faults         |

### Data Characteristics

* 18 sensor channels
* Multivariate time-series engine telemetry
* Flight condition parameters
* Sliding window sequence generation
* Delta feature augmentation
* Savitzky–Golay smoothing
* MinMax normalization


# Model Performance

| Metric       | Result              |
| ------------ | ------------------- |
| RMSE         | 8.13 ± 0.13         |
| MAE          | 5.79 ± 0.05         |
| R² Score     | 0.869 ± 0.004       |
| NASA S-Score | 7,958,665 ± 368,428 |

# Baseline Comparison

| Model       | Parameters | RMSE  | R²    | NASA S-Score |
| ----------- | ---------- | ----- | ----- | ------------ |
| CNN         | 105K       | 8.706 | 0.849 | 8,809,529    |
| BiLSTM      | 588K       | 7.905 | 0.876 | 7,736,739    |
| Transformer | 804K       | 8.231 | 0.865 | 7,896,482    |
| Hybrid IPMS | 924K       | 8.190 | 0.867 | 7,621,572    |


# Explainable AI Features

The system integrates SHAP-based explainability for transparent prediction analysis.

## Explainability Capabilities

* Global sensor importance visualization
* Sensor-wise contribution analysis
* Dynamic explanation generation
* Physics-based degradation interpretation
* Interactive SHAP dashboards

### Top Influential Sensors

| Sensor | Physical Interpretation                  |
| ------ | ---------------------------------------- |
| Nc     | Core speed degradation                   |
| T48    | High-pressure turbine outlet temperature |
| T50    | Low-pressure turbine outlet temperature  |
| Ps30   | Compressor pressure degradation          |
| Wf     | Fuel flow compensation                   |


# Dashboard Features

The project includes a fully interactive Streamlit dashboard.

## Dashboard Pages

| Page           | Features                                 |
| -------------- | ---------------------------------------- |
| Landing Page   | Metrics overview and navigation          |
| Engine Monitor | Real-time RUL gauge and anomaly timeline |
| SHAP Explainer | Sensor importance and explainability     |
| Manual Input   | Interactive sensor simulation            |
| Model Overview | Training curves and baseline analysis    |



# Project Structure
IPMS/
│
├── dashboard/
│   ├── app.py
│   ├── model_loader.py
│   ├── assets/
│   └── pages/
│
├── data/
│
├── model_weights/
│
├── publication_results/
│
├── notebooks/
│
├── requirements.txt
│
└── README.md


# Installation
## Prerequisites

* Python 3.8 or higher
* pip package manager

---

## Clone Repository

```bash
git clone https://github.com/sangamithrasaravanan123/IMPS.git
cd IMPS
```

---

## Install Dependencies

```bash
pip install -r dashboard/requirements.txt
```

### Main Dependencies

* streamlit
* torch
* plotly
* numpy
* pandas
* scikit-learn
* scipy
* Pillow

---

# Running the Dashboard

## Navigate to Dashboard Directory

```bash
cd dashboard
```

## Launch Streamlit Application

```bash
streamlit run app.py
```

## Open in Browser

```text
http://localhost:8501
```

---

# Training Configuration

| Parameter               | Value                 |
| ----------------------- | --------------------- |
| Optimizer               | AdamW                 |
| Learning Rate Scheduler | Cosine Warm Restarts  |
| Loss Function           | Asymmetric Huber Loss |
| Batch Size              | 512                   |
| Hardware Used           | NVIDIA Tesla T4 GPU   |
| Deep Learning Framework | PyTorch               |



# Hardware Requirements

| Requirement       | Minimum                 |
| ----------------- | ----------------------- |
| RAM               | 8 GB                    |
| GPU (Recommended) | NVIDIA CUDA-enabled GPU |
| Storage           | ~5 GB                   |
| OS                | Windows / Linux / macOS |

