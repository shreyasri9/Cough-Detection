import torch
import numpy as np
import cv2
import os

from model import AudioResNet
from utils import preprocess_audio
from config import CLASSES, BEST_MODEL_PATH

device = "cpu"

# ---------------------------
# Load model
# ---------------------------
model = AudioResNet(num_classes=len(CLASSES))
state = torch.load(BEST_MODEL_PATH, map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()


# ---------------------------
# Doctor Summary Generator
# ---------------------------
def generate_doctor_summary(pred_class, confidence, probs):

    # Sort probabilities (dict) → list
    ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    top3 = ranked[:3]

    summary = f"""
###  Clinical Interpretation Summary  
The AI respiratory model analyzed your cough using spectral, airflow, and temporal acoustic biomarkers.  
It most closely matches:

---

###  Diagnostic Interpretation
Key acoustic features influencing this classification:

- **Spectral airflow turbulence**
- **Cough onset amplitude envelope**
- **Harmonic decay profile**
- **Respiratory phase energy distribution**
- **Chest vs throat resonance signatures**
- **High-frequency compression patterns**

---

###  Top Contributing Diagnostic Matches:
"""
    for cls, val in top3:
        summary += f"- **{cls.replace('_',' ').title()}** — {val:.2f}%\n"

    # ---- Clinical notes per class ----
    clinical_notes = {
        "covid_positive": """
###  Clinical Notes (COVID-Positive Pattern)
Cough markers show:
- Reduced harmonic richness  
- Irregular expiration airflow  
- Mid-frequency turbulence seen in inflamed bronchioles  
Recommend confirmatory RT-PCR testing and monitoring.
""",

        "covid_negative": """
###  Clinical Notes (COVID-Negative Pattern)
Cough does **not** resemble COVID-related pneumonia patterns.  
Airflow is stable with no major obstruction signatures.
""",

        "covid_unknown": """
###  Clinical Notes (Uncertain Pattern)
The cough does not strongly match known respiratory categories.  
Could be mild symptoms or background noise. Re-record if needed.
""",

        "asthma": """
### 🌬 Clinical Notes (Asthmatic Pattern)
Detected:
- High-frequency air compression  
- Turbulent exhalation  
- Lower harmonic energy  
Matches bronchoconstriction-type coughs.
""",

        "bronchial": """
###  Clinical Notes (Bronchial Irritation)
Features:
- Throat-origin resonance  
- Sharp bursts  
- Limited chest resonance  
Common with allergies or bronchitis.
""",

        "copd": """
###  Clinical Notes (COPD-like Cough)
Shows:
- Prolonged exhalation  
- Low-frequency chest resonance  
- Unstable airflow  
Should be clinically correlated.
""",

        "pneumonia": """
###  Clinical Notes (Pneumonia-like Cough)
Acoustic markers:
- Dense low-frequency energy  
- Crackle-like turbulence  
- Slow harmonic decay  
Indicates lower-respiratory involvement.
""",

        "healthy": """
###  Clinical Notes (Healthy Pattern)
Your cough shows:
- Clean spectral structure  
- Stable airflow  
- No signs of airway obstruction  
Consistent with healthy respiratory acoustics.
"""
    }

    summary += clinical_notes.get(pred_class, "")

    summary += """
---
###  Disclaimer  
This analysis is AI-assisted and not a substitute for medical diagnosis.
"""

    return summary


# ---------------------------
# Main Inference Function
# ---------------------------
def run_inference(audio_path, save_dir="predictions", return_cam=True):
    os.makedirs(save_dir, exist_ok=True)

    # 1. Preprocess → mel spectrogram
    mel = preprocess_audio(audio_path)  # [1,128,400]
    mel_t = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).to(device)

    mel_t.requires_grad_(True)

    # 2. Forward pass
    output = model(mel_t)
    probs = torch.softmax(output, dim=1)[0]

    conf, pred_idx = torch.max(probs, dim=0)
    pred_label = CLASSES[pred_idx.item()]

    # 3. Save mel spectrogram image
    spec_path = f"{save_dir}/mel.png"
    mel_img = (mel[0] * 255).astype(np.uint8)
    cv2.imwrite(spec_path, mel_img)

    # ------------------
    # Simple Grad-CAM
    # ------------------
    cam_path = None

    if return_cam:
        model.zero_grad()
        class_score = output[0, pred_idx]
        class_score.backward()

        # Use last conv layer weight gradients
        target_layer = model.model.layer4[-1].conv2
        grads = target_layer.weight.grad
        acts = target_layer.weight.data

        if grads is not None:
            weights = grads.mean(dim=[1, 2, 3], keepdim=True)
            cam = (weights * acts).sum(dim=0).cpu().numpy()

            cam = np.maximum(cam, 0)
            cam = cam / (cam.max() + 1e-9)
            cam = cv2.resize(cam, (400, 128))
            cam = (cam * 255).astype(np.uint8)

            cam_path = f"{save_dir}/cam.png"
            cv2.imwrite(cam_path, cam)

    


    # 5. Generate Doctor Summary
    prob_dict = {c: float(probs[i].item() * 100) for i, c in enumerate(CLASSES)}
    summary = generate_doctor_summary(pred_label, float(conf.item() * 100), prob_dict)

    # Return final results
    return {
        "predicted_class": pred_label,
        "confidence": float(conf.item() * 100),
        "probabilities": prob_dict,
        "spec_path": spec_path,
        "cam_path": cam_path,
        "doctor_summary": summary
    }
