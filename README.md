AI Respiratory Cough Classification System

A complete end-to-end system for diagnosing respiratory conditions from cough audio using deep learning.
This project includes dataset preprocessing, AudioResNet18-based training, Grad-CAM explainability, model evaluation, Flask API deployment, and a Streamlit web interface for interactive use.

Project Overview

This system analyzes cough audio to classify the following respiratory conditions:
Asthma
Bronchial Irritation
COPD
COVID-Negative
COVID-Positive
COVID-Unknown
Healthy
Pneumonia

It converts raw audio into mel-spectrograms, applies a modified ResNet18 architecture for feature extraction, uses Grad-CAM for explainability, and exposes predictions through both an API and a web UI.

Key Features

Core Model

Based on AudioResNet18 (ResNet18 adapted for spectrogram input).
Accepts standardized mel-spectrograms of size 1 × 128 × 400.
Trained using cross-entropy loss with Adam optimizer.
Includes frequency and time masking for data augmentation.

Explainability

Integrated Grad-CAM visualization.
Highlights critical frequency-time regions influencing predictions.
Helps interpret airflow patterns, turbulence, and resonance characteristics.

Deployment

Flask API for real-time inference at /predict.

Streamlit Web App with:
Audio upload
Live microphone recording
Probability bars
Spectrogram visualization
Grad-CAM heatmaps
Doctor-style report summaries

Evaluation

Macro F1: 0.7789
Micro F1: 0.9000
Per-class F1, precision, recall available in evaluation report.
Confusion matrix generated for all 8 classes.

Directory Structure

project/
│
├── src/
│   ├── train.py                  # Training script
│   ├── model.py                  # AudioResNet18 implementation
│   ├── dataset.py                # MelSpectrogram dataset loader
│   ├── utils.py                  # Audio preprocessing, spectrogram tools
│   ├── predict.py                # End-to-end inference + Grad-CAM
│   ├── api_server.py             # Flask API server
│   ├── web_app.py                # Streamlit UI
│   ├── compute_f1.py             # Evaluation metrics
│   ├── prepare_dataset.py        # Dataset processing and folder creation
│   └── config.py                 # Configurations and paths
│
├── data/
│   ├── train/                    # Preprocessed training data
│   ├── val/                      # Validation data
│   └── test/                     # Test data
│
├── models/
│   └── best_model.pth            # Saved trained model
│
├── predictions/
│   ├── mel.png                   # Spectrogram output
│   ├── cam.png                   # Grad-CAM output
│   └── evaluation_report.json    # F1 scores, confusion matrix, metrics
│
├── README.md
└── requirements.txt

Installation
1. Create Virtual Environment
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

2. Install Dependencies
pip install -r requirements.txt

Training the Model

Run:
python src/train.py

Outputs:
Best model saved at: models/best_model.pth
Training / validation accuracy printed per epoch

Running Inference
Local Test Script
python src/test_predict.py

Sample Output
Predicted class
Probability distribution
Grad-CAM heatmap
Mel-spectrogram
Doctor summary

Running the API

Start the Flask server:
python src/api_server.py

Send request using curl:
curl -X POST -F "file=@sample.wav" http://127.0.0.1:5000/predict

Running the Web App
streamlit run src/web_app.py

Features include:
Audio file upload
Live microphone recording
Real-time prediction
Acoustic visualizations
Doctor-style summary

Evaluation: F1 Score and Confusion Matrix
Run:
python src/compute_f1.py

Outputs:
Macro F1 score
Micro F1 score
Per-class precision, recall, F1
Confusion matrix (stored in predictions/)

Methodology Summary

Audio Acquisition
Raw cough audio collected across 8 respiratory conditions.

Preprocessing
Resampling to 16 kHz
Normalization
Conversion to mel-spectrogram
Padding/truncation to fixed length

Feature Extraction using AudioResNet18
Learnable filters capture temporal and spectral features
Deep layers extract disease-relevant markers
Final layer outputs multi-class probabilities

Explainability via Grad-CAM
Identifies influential regions in spectrogram
Ensures transparency and medical interpretability

Deployment
Flask API for programmatic access
Streamlit frontend for user-facing diagnosis

Results Summary

High performance across majority of classes.
Strong discrimination for asthma, COPD, pneumonia, healthy, and COVID-negative.
Lower performance for COVID-positive and COVID-unknown due to limited dataset size.
Confusion matrix and F1 evaluation provided for detailed analysis.

Future Improvements

Increase dataset for minority classes (COVID-positive, COVID-unknown).
Introduce noise-robust training.
Use transformer-based audio encoders for improved temporal modeling.
Deploy using Docker or Cloud (AWS/GCP).