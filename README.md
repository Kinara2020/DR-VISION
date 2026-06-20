# 👁️ RetinaScan-AI

> AI-powered Diabetic Retinopathy severity classifier using 
> EfficientNetB4 with Grad-CAM explainability.

## Motivation
Diabetic Retinopathy (DR) is one of the leading causes of 
preventable blindness worldwide, affecting 1 in 3 diabetic 
patients. Early detection is critical but requires specialist 
ophthalmologists — a resource scarce in developing regions.

RetinaScan-AI demonstrates how deep learning and explainable 
AI can assist early screening by providing both severity 
predictions and visual evidence through Grad-CAM heatmaps, 
making AI decisions interpretable for clinical use.

## Architecture
```
Fundus Image (uploaded by user)
        ↓
  Preprocessing (Resize 224×224, Normalize)
        ↓
  EfficientNetB4 (fine-tuned on APTOS 2019)
        ↓
  5-Class Severity Prediction
        ↓
  Grad-CAM Visualization (heatmap overlay)
        ↓
  Flask REST API
        ↓
  React Dashboard (confidence + history)
```

## Model Performance

| Metric            | Score  |
|-------------------|--------|
| Weighted F1       | 0.80   |
| Weighted AUC      | 0.96   |
| No DR F1          | 0.97   |
| Mild DR F1        | 0.57   |
| Moderate DR F1    | 0.78   |
| Severe DR F1      | 0.33   |
| Proliferative F1  | 0.45   |

## Training Details

| Parameter         | Value                        |
|-------------------|------------------------------|
| Base Model        | EfficientNetB4 (ImageNet)    |
| Fine-tuning       | Full network                 |
| Dataset           | APTOS 2019 (3,662 images)    |
| Train/Val Split   | 80/20 stratified             |
| Optimizer         | AdamW (lr=3e-4, wd=1e-4)    |
| Scheduler         | OneCycleLR                   |
| Loss Function     | CrossEntropyLoss             |
| Input Size        | 224×224                      |
| Batch Size        | 64                           |
| Epochs            | 8                            |
| Hardware          | Google Colab T4 GPU          |
| Training Time     | ~30 minutes                  |

## Classes

| ID | Class            | Description                        |
|----|------------------|------------------------------------|
| 0  | No DR            | No diabetic retinopathy            |
| 1  | Mild DR          | Minor microaneurysms               |
| 2  | Moderate DR      | More than mild, less than severe   |
| 3  | Severe DR        | Extensive retinal damage           |
| 4  | Proliferative DR | Advanced — immediate treatment     |

## Tech Stack
- **Model:** EfficientNetB4, PyTorch, Grad-CAM
- **Backend:** Flask, SQLite
- **Frontend:** React, Vite, TailwindCSS
- **Training:** Google Colab T4 GPU

## Features
- Upload retinal fundus image for instant analysis
- 5-class DR severity grading with confidence scores
- Per-class probability breakdown
- Grad-CAM heatmap localizing pathological regions
- Patient history logging with timestamps
- Severity-coded UI (green → red escalation)

## Run Locally

### Backend
```bash
cd backend
pip install -r requirements.txt
python app.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

Open `localhost:5173`

## Known Limitations
- Class imbalance in dataset affects minority class F1
  (Severe: 193 samples vs No DR: 1805 samples)
- Grad-CAM highlights correlation, not clinical causation
- Not validated on external clinical datasets
- Not intended for clinical diagnosis — research/demo only

## Future Work
- Add class-weighted loss to handle imbalance
- Train on larger datasets (EyePACS, Messidor-2)
- Add uncertainty quantification (MC Dropout)
- Deploy with patient authentication system
- Extend to other retinal diseases (AMD, glaucoma)

## Results Interpretation
AUC (0.96) is higher than F1 (0.80) because AUC measures 
the model's ability to rank predictions across thresholds, 
while F1 reflects actual classification performance. The gap 
is explained by class imbalance — minority classes (Severe, 
Proliferative) have fewer training samples, reducing F1 
while AUC remains robust.

## Dataset
APTOS 2019 Blindness Detection
- 3,662 retinal fundus images
- 5 severity classes labelled by clinicians
- Source: Aravind Eye Hospital, India

