# 🏥 Personalized Preventive Healthcare Recommendation System

A beginner/intermediate-friendly end-to-end Data Science project that predicts
health risks, generates personalized recommendations, and displays results in an
interactive Streamlit dashboard.

---

## 📁 Project Structure

```
healthcare_recommendation_system/
├── app.py                          # Streamlit dashboard (main entry point)
├── requirements.txt
├── README.md
│
├── data/                           # Place downloaded CSVs here
│   ├── diabetes.csv                # Pima Indians Diabetes (Kaggle/UCI)
│   └── heart.csv                  # UCI Heart Disease (Kaggle)
│
├── models/
│   ├── train_models.py             # Training script — run once
│   ├── predictor.py                # Inference wrapper
│   └── saved/                     # Auto-created; stores .pkl files
│
├── utils/
│   ├── health_calculations.py      # BMI, health score, health age
│   ├── recommendations.py          # Rule-based recommendation engine
│   ├── alerts.py                   # Emergency threshold alerts
│   ├── visualizations.py           # All matplotlib charts
│   └── report_generator.py        # PDF report (fpdf2)
│
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Model_Training_and_Evaluation.ipynb
│   └── 03_Health_Score_and_Recommendations.ipynb
│
└── reports/                        # (optional) save generated PDFs here
```

---

## 🚀 Setup & Run

### 1. Clone / download the project

```bash
cd healthcare_recommendation_system
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Download real datasets

| Dataset | Link |
|---------|------|
| Pima Indians Diabetes | https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database |
| UCI Heart Disease | https://www.kaggle.com/datasets/ronitf/heart-disease-uci |

Save as `data/diabetes.csv` and `data/heart.csv`.  
**If skipped, the app uses synthetic data automatically.**

### 5. Train ML models

```bash
python models/train_models.py
```

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🧠 ML Models Used

| Model | Diabetes Typical Acc | Heart Typical Acc |
|-------|---------------------|-------------------|
| Logistic Regression | ~77% | ~83% |
| Decision Tree | ~74% | ~79% |
| **Random Forest** | **~80%** | **~85%** |

- All models use `StandardScaler` preprocessing.
- Best model (Random Forest) is saved and used in the app.
- Family history adds a **+10% probability adjustment**.
- Evaluation: Accuracy, ROC-AUC, Confusion Matrix, Classification Report.

---

## 📊 Features Explained

### Inputs
| Input | Description |
|-------|-------------|
| Age, Weight, Height, Waist | Body metrics |
| Heart Rate | Resting beats per minute |
| Cholesterol | Total serum cholesterol (mg/dL) |
| Glucose | Fasting blood glucose (mg/dL) |
| Sleep | Hours per night |
| Stress | Self-reported 1–10 scale |
| Exercise Days | Days per week |
| Smoking | Smoker / Non-smoker |
| Alcohol | Consumption frequency |
| Family History | Diabetes / Heart Disease |

### Outputs
| Output | Description |
|--------|-------------|
| BMI | Body Mass Index + category |
| Health Score | 0–100 (Excellent / Moderate / High Risk) |
| Lifestyle Age | Biological age based on habits |
| Disease Risk | Diabetes + Heart Disease probability (%) |
| Overall Risk | Low / Medium / High |
| Recommendations | Diet, exercise, sleep, stress, medical |
| Feature Importance | Which inputs drive predictions |
| Simulator | Virtual lifestyle change impact |
| PDF Report | Downloadable health summary |

---

## 🔬 Explainability (XAI)

Random Forest feature importances are used to show which biomarkers and
lifestyle factors drive each prediction. The app also provides human-readable
reasoning ("Your glucose is in the diabetic range — key risk factor").

---

## 🚨 Emergency Alert Thresholds

| Metric | Warning | Critical |
|--------|---------|----------|
| Glucose (mg/dL) | ≥ 126 | ≥ 300 |
| Cholesterol (mg/dL) | ≥ 240 | ≥ 300 |
| Heart Rate (bpm) | ≥ 100 or < 50 | ≥ 130 |

---

## 📝 Dataset Column Guide

### Diabetes (Pima Indians)
| Column | Meaning |
|--------|---------|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose (2hr oral glucose tolerance test) |
| BloodPressure | Diastolic BP (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-Hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Family diabetes history score |
| Age | Age in years |
| Outcome | 1 = diabetic, 0 = non-diabetic |

### Heart Disease (UCI)
| Column | Meaning |
|--------|---------|
| age | Age in years |
| sex | 1 = male, 0 = female |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dL) |
| fbs | Fasting blood sugar > 120 mg/dL (1 = true) |
| restecg | Resting ECG results (0–2) |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina (1 = yes) |
| oldpeak | ST depression induced by exercise |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels (0–3) |
| thal | Thalassemia (0–3) |
| target | 1 = heart disease, 0 = no |

---

## 🎓 Viva / Interview Questions

1. **Why do you replace zeros with medians in the diabetes dataset?**  
   Zero values in medical columns (glucose, BMI etc.) are biologically impossible and represent missing data. The median is robust to outliers compared to the mean.

2. **What is StandardScaler and why use it?**  
   It transforms features to zero mean and unit variance. Logistic Regression and SVM are sensitive to feature scale; tree-based models are not, but we scale for consistency.

3. **Why Random Forest over Decision Tree?**  
   Random Forest is an ensemble of trees trained on random subsets (bagging), which reduces variance and overfitting, giving better generalisation.

4. **What does ROC-AUC measure?**  
   Area under the Receiver Operating Characteristic curve. AUC = 1.0 is perfect; 0.5 is random. It measures how well the model separates classes across all thresholds.

5. **What is family-history risk adjustment?**  
   We add 10% to the base predicted probability for patients with a first-degree relative with the condition, reflecting the known genetic contribution.

6. **How is Health Age different from chronological age?**  
   Health Age estimates the age your body "feels" based on lifestyle. Smoking, poor sleep, and high BMI increase it; regular exercise and good sleep decrease it.

7. **How does the Improvement Simulator work?**  
   It re-calculates health score, disease probabilities, and health age with hypothetical lifestyle values, holding fixed factors (like biomarkers) constant.

8. **Name two limitations of this project.**  
   (a) Rule-based components (health score, recommendations) are not data-derived. (b) Synthetic data has idealized distributions — real clinical data would likely be noisier.

---

## 📄 Resume Description

> **Personalized Preventive Healthcare Recommendation System** — Built an end-to-end
> Python/Streamlit application that predicts diabetes and heart disease risk using
> Logistic Regression, Decision Tree, and Random Forest classifiers trained on UCI
> public datasets. Implemented BMI calculation, rule-based health scoring (0–100),
> lifestyle age estimation, family-history risk adjustment, and a personalized
> recommendation engine covering diet, exercise, sleep, and stress management.
> Integrated feature importance-based explainability, an improvement simulator,
> Matplotlib visualizations, emergency health alerts, and a downloadable PDF report.
> Achieved ~80% accuracy (Random Forest, diabetes) with cross-validation and ROC-AUC
> evaluation.

---

## ⚙️ Workflow Summary

```
User Input (Streamlit Sidebar)
         ↓
Preprocessing (BMI, encoding, scaling)
         ↓
ML Prediction (Diabetes + Heart Disease)
         ↓
Family History Adjustment
         ↓
Overall Risk Classification
         ↓
Health Score + Health Age (rule-based)
         ↓
Recommendations + Alerts
         ↓
Visualizations + PDF Report
```

---

*Disclaimer: For educational purposes only. Not a substitute for professional medical advice.*
