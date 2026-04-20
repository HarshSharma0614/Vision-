# NeuralFew — Low-Data Learning System
### Full-Stack Flask + ML Project

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python app.py

# 3. Open browser
# Landing Page:  http://localhost:5000/home
# App (Sign In):  http://localhost:5000/
```

## 📁 Project Structure

```
NeuralFew/
├── app.py               ← Flask backend (auth, API routes)
├── requirements.txt     ← Python dependencies
├── augmentation.py      ← Data augmentation logic
├── data_analysis.py     ← Dataset analysis
├── evaluation.py        ← Model evaluation & metrics
├── model_building.py    ← Transfer learning model builder
├── prediction.py        ← Inference engine
├── preprocessing.py     ← Image preprocessing pipeline
├── training.py          ← Model training with callbacks
├── templates/
│   ├── landing.html     ← NeuralFew marketing landing page
│   ├── signin.html      ← Login page
│   ├── signup.html      ← Register page
│   ├── dashboard.html   ← Main dashboard
│   ├── datasets.html    ← Dataset upload & management
│   ├── data_analysis.html
│   ├── preprocessing.html
│   ├── augmentation.html
│   ├── model_building.html
│   ├── training.html
│   ├── evaluation.html
│   ├── prediction.html
│   ├── models.html      ← Saved models library
│   ├── history.html     ← Prediction history
│   ├── shared.css       ← Unified design system
│   └── shared-bg.js     ← Ambient background animations
├── uploads/             ← User dataset uploads (auto-created)
└── outputs/             ← Processed outputs (auto-created)
```

## 🔗 Routes

| URL | Page |
|-----|------|
| `/home` | Landing page (NeuralFew) |
| `/` | Sign In (or Dashboard if logged in) |
| `/signup` | Register |
| `/dashboard` | Main app dashboard |
| `/datasets.html` | Upload & manage datasets |
| `/data_analysis.html` | Step 1 — Analyze |
| `/preprocessing.html` | Step 2 — Preprocess |
| `/augmentation.html` | Step 3 — Augment |
| `/model_building.html` | Step 4 — Build Model |
| `/training.html` | Step 5 — Train |
| `/evaluation.html` | Step 6 — Evaluate |
| `/prediction.html` | Step 7 — Predict |
| `/models.html` | Saved Models |
| `/history.html` | Prediction History |

## 📱 Mobile Support
- Hamburger menu (☰) on screens ≤ 768px
- Full-screen mobile navigation drawer
- 🏠 Home button on every page (fixed bottom-right)
- Responsive grid layouts

## 🧠 ML Pipeline
1. Upload a ZIP of image folders (one folder per class, min 50 images)
2. Analyze class distribution
3. Preprocess (resize + normalize)
4. Augment (3× data multiplication)
5. Build model (MobileNetV2 or ResNet50)
6. Train with EarlyStopping + Dropout
7. Evaluate with confusion matrix & F1 scores
8. Predict on new images
