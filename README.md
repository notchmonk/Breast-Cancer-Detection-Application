# 🩺 ClinicalAI — Breast Cancer Detection & Decision Support System

An end-to-end clinical AI application that classifies breast tumors as **malignant or benign** using a calibrated Random Forest model, explains every prediction with SHAP and LIME, and presents findings through a doctor-facing Streamlit dashboard — complete with audit logging and clinician feedback collection.

---

## 🔬 What This Project Does

This system takes the 30 cytological measurements from a Fine Needle Aspiration (FNA) report and produces:
- A **malignancy probability score** with a 5-tier risk classification (High / Moderate / Borderline / Low risk)
- A **clinical summary** written in plain language for the attending physician
- **SHAP-based feature contribution charts** explaining exactly which measurements drove the prediction
- A **patient vs. reference range plot** comparing each value against known benign/malignant distributions
- A **full 30-feature contribution table** with directional impact and clinical context
- A **clinician feedback form** tied to each report for audit and model improvement

---

## 🧠 Model & Methodology

| Component | Detail |
|---|---|
| **Algorithm** | Random Forest Classifier |
| **Dataset** | Wisconsin Breast Cancer Dataset (n = 569, 30 features) |
| **Optimization target** | Recall — minimizes false negatives (missed malignancies) |
| **Tuning** | RandomizedSearchCV over 40 iterations, 5-fold Stratified CV |
| **Calibration** | Isotonic Regression via `CalibratedClassifierCV` |
| **XAI — Global** | SHAP TreeExplainer: Summary plot, Feature importance bar, Dependence plot |
| **XAI — Local** | SHAP Force plots (per-patient), LIME tabular explanations |

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | ~97% |
| Recall (Malignant) | ~98% ← primary target |
| ROC-AUC | ~99% |

> **Why optimize for Recall?** In cancer diagnosis, a false negative (missed malignancy) is clinically far more dangerous than a false alarm. The model is intentionally tuned to minimize missed cases.

---

## 🖥️ Application Features

- **Doctor-facing UI** built with Streamlit — clean clinical theme, no ML jargon
- **Interactive sidebar** for entering all 30 FNA measurements with labeled inputs
- **Risk gauge** showing malignancy probability as a visual dial
- **Waterfall chart** showing top 10 SHAP feature contributions per prediction
- **Reference range chart** comparing patient values against benign/malignant population ranges
- **Audit log** (`audit_log.jsonl`) — every prediction is timestamped and saved
- **Clinician feedback** (`clinician_feedback.jsonl`) — doctors can agree/disagree with the AI and rate usefulness
- **Session state management** — stable patient/report IDs across widget interactions
- Deployable on **Google Colab via pyngrok** for instant public URL sharing

---

## 🗂️ Project Structure

```
├── app.py                          # Streamlit frontend — doctor-facing UI
├── breast_cancer_detection_model.py # Model training, evaluation, SHAP/LIME analysis
├── rf_model.pkl                    # Trained + calibrated Random Forest (generated)
├── shap_explainer.pkl              # SHAP TreeExplainer (generated)
├── calibration_thresholds.json     # Risk tier probability thresholds (generated)
├── shap_percentiles.json           # SHAP impact tier cutoffs (generated)
├── audit_log.jsonl                 # Auto-generated prediction audit trail
└── clinician_feedback.jsonl        # Auto-generated clinician feedback log
```

---

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install streamlit scikit-learn shap lime plotly joblib pyngrok
```

### 2. Train the model
Run `breast_cancer_detection_model.py` (or the Colab notebook) to generate the four model artifact files.

### 3. Launch the app
```bash
streamlit run app.py
```

Or use the **pyngrok launcher** in the notebook (Cell 4) to get a shareable public URL instantly.

---

## 🛠️ Tech Stack

`Python` · `Scikit-learn` · `SHAP` · `LIME` · `Streamlit` · `Plotly` · `Pandas` · `NumPy` · `Joblib` · `pyngrok`

---

## ⚠️ Disclaimer

This tool is an **AI-assisted decision support system** intended to assist — not replace — clinical judgment by qualified healthcare professionals. All AI assessments must be reviewed and confirmed by a licensed clinician. This application must not be used as the sole basis for diagnosis or treatment decisions.

---

## 📄 Dataset

[Wisconsin Breast Cancer Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) — available directly via `sklearn.datasets.load_breast_cancer()`. 569 patients, 30 features derived from digitized FNA images of breast masses.
