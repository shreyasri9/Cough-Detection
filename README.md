<p align="center">
  <img src="https://raw.githubusercontent.com/github/explore/main/topics/ai/ai.png" width="120" />
</p>

<h2 align="center">Cough Detection using AudioResNet18 & Grad-CAM</h2>

<p align="center">
  Deep Learning System for Respiratory Disease Classification from Cough Audio
</p>
Cough Detection using AudioResNet18 and Grad-CAM

A deep learning system for diagnosing respiratory conditions from cough audio recordings using a modified ResNet-18 architecture, mel-spectrogram features, and Grad-CAM interpretability.

1. Overview

This project implements an end-to-end AI pipeline capable of:
Preprocessing cough audio into mel-spectrograms
Training a CNN-based classifier (AudioResNet18)
Deploying predictions via a Flask API
Visualizing model attention using Grad-CAM
Providing a Streamlit web interface for recording or uploading audio
Delivering clinical-style summaries of predictions
The system classifies coughs into eight conditions:
Asthma
Bronchial irritation
COPD
COVID-19 Negative
COVID-19 Positive
COVID-19 Unknown
Healthy
Pneumonia

2. System Architecture
The project uses the following layered architecture:

2.1 Data Layer
Input: Raw .wav/.mp3 cough audio
Preprocessing: Resampling, mel-spectrogram extraction, normalization
Augmentations: Padding/truncation to fixed length

2.2 Feature Extraction
Mel-spectrogram (128 × 400)
Optionally log-scaled mel-spectrogram

2.3 Model Architecture
A modified ResNet-18 backbone trained on spectrogram images:
Input: (1 × 128 × 400) spectrogram
Stem: 7×7 conv + maxpool
Convolutional blocks (residual)
Global average pooling
Fully connected classifier
Softmax over 8 classes

2.4 Explainability (Grad-CAM)
Grad-CAM highlights time–frequency regions that influence the model’s decision:
Gradients from final convolutional layer
Channel-wise average weighting
Heatmap overlayed on spectrogram

2.5 Deployment Pipeline
Flask backend receives an audio file
Preprocess → Inference → Generate spectrograms & Grad-CAM
Returns JSON with diagnosis, probabilities, file paths, and medical summary
Streamlit UI handles uploading/recording and visualizes results

3. Directory Structure
Cough-Detection/
│
├── src/
│   ├── api_server.py          # Flask backend
│   ├── web_app.py             # Streamlit UI
│   ├── model.py               # AudioResNet18 architecture
│   ├── dataset.py             # Mel spectrogram dataset class
│   ├── train.py               # Model training
│   ├── eval.py                # Validation and metrics
│   ├── compute_f1.py          # Full F1 score evaluation
│   ├── predict.py             # Main inference logic + GradCAM
│   ├── utils.py               # Audio preprocessing, helpers
│   └── config.py              # Global settings and paths
│
├── data/
│   ├── train/
│   ├── val/
│   └── test/
│
├── models/
│   └── best_model.pth
│
├── predictions/
│   ├── mel.png
│   ├── cam.png
│   └── evaluation_report.json
│
├── README.md
└── requirements.txt

4. Installation & Requirements
4.1 Create Virtual Environment
python -m venv venv
venv\Scripts\activate
4.2 Install Dependencies
pip install -r requirements.txt

5. Training the Model
To begin training:
python src/train.py

Training outputs include:
Accuracy & loss per epoch
Best model saved to models/best_model.pth
Validation accuracy auto-tracked

6. Running the API
Start Flask server:
python src/api_server.py

Default endpoint:
http://127.0.0.1:5000/predict

Send a request via cURL:
curl.exe -X POST -F "file=@cough.wav" http://127.0.0.1:5000/predict

7. Running the Streamlit Web App
streamlit run src/web_app.py


Features:
Upload audio file
Live microphone recording
Model prediction
Spectrogram visualization
Grad-CAM heatmap
Clinical-style explanation

8. Evaluation & Metrics
Use:
python src/compute_f1.py

Outputs:
Per-class precision, recall, F1
Macro and micro F1
Confusion matrix
JSON evaluation export

Your results:
Macro F1: 0.7789
Micro F1: 0.9000

Best performance: COPD, Pneumonia, Asthma
Worst performance: COVID-Unknown (very low dataset support)

9. Results Visualization
The system generates:
Mel-spectrogram
Grad-CAM heatmap
Confidence probabilities
Confusion matrix (optional)

10. Technologies Used
Deep Learning
PyTorch
Torchvision
ResNet18 backbone
Grad-CAM for explainability
Audio Processing
Librosa
Soundfile
Deployment
Flask
Streamlit
Requests
Visualization
Matplotlib
Seaborn (optional)
OpenCV

11. Key Advantages

Works with noisy real-world cough audio
Lightweight model suitable for CPU inference
Explainable AI via Grad-CAM
Multi-disease classification
User-friendly Streamlit UI

12. Limitations
COVID-Unknown class has insufficient data
Performance varies by microphone/environment
Not a replacement for medical diagnosis

13. Future Work
Add larger and balanced datasets
Integrate attention-based models (e.g., AST, PANNs)
Improve Grad-CAM smoothing
Add 3D and better spectrogram visualizations
Deploy on mobile
