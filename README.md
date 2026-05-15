# UMD Counseling Center - No-Show Prediction System

A machine learning project built as part of DATA759 at the University of Maryland. The goal is to predict which counseling appointments are likely to be missed, and use those predictions to send smarter, tiered SMS reminders to students before their session.

This is **Approach B** of the project - the enhanced version built on a synthetic dataset calibrated to UMD counseling patterns. The plan is to replace the synthetic data with real Counseling Center records once they become available.

---

## Project Structure

```
umd_counseling_noshows/
├── app.py                          # Streamlit dashboard
├── requirements.txt
├── ucc-logo_0.avif                 # UMD Counseling Center logo
├── .streamlit/
│   └── config.toml                 # Theme config
├── src/
│   └── generate_data.py            # Synthetic dataset generator
├── data/
│   └── synthetic/
│       └── umd_counseling_appointments.csv
├── models/
│   ├── best_model_v2.pkl           # Final model (Logistic Regression)
│   ├── feature_list.pkl            # 25 features used by the model
│   └── best_threshold.pkl          # Optimized threshold (0.41)
└── notebooks/
    ├── 01_eda.ipynb                # Exploratory data analysis
    ├── 02_modeling.ipynb           # Model training and comparison
    ├── 03_dashboard.ipynb          # Dashboard prototyping
    └── 04_model_improvement.ipynb  # Threshold tuning and ensemble testing
```

---

## How to Run

**1. Clone the repo**
```bash
git clone <your-repo-url>
cd umd_counseling_noshows
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Launch the dashboard**
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Dataset

Real appointment data from the UMD Counseling Center was not available during this project because the data involves sensitive student mental health records and is still being consolidated across internal systems.

We used the [Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) dataset by Jonihoppen on Kaggle as a structural reference, and generated a synthetic dataset on top of it calibrated to UMD counseling statistics.

The synthetic dataset has:
- 8,000 appointments
- 1,500 unique students
- 15 counselors
- Fall 2025 and Spring 2026 semesters
- 25 feature columns including student ID, GPA, year of study, mental health severity
- Baseline no-show rate of 22.6%

---

## Model

| Detail | Value |
|---|---|
| Algorithm | Logistic Regression |
| Training | 5-fold cross-validation |
| Class imbalance | class_weight=balanced |
| CV AUC | 0.601 |
| Recall (no-show) | 81.7% |
| Decision threshold | 0.41 (F1-optimized) |

The AUC of 0.601 is lower than expected because the synthetic data has limited signal. With real UMD appointment records, we expect the AUC to improve to somewhere in the 0.75 to 0.85 range.

---

## Risk Tiers

| Tier | Condition | Action |
|---|---|---|
| Low | Probability below 0.20 | Standard SMS reminder |
| Medium | Probability 0.20 to 0.41 | Early reminder + reschedule link |
| High | Probability above 0.41 | Personal check-in with flexible options |

---

## Dashboard Features

- **Student lookup** by ID across the full cohort
- **Appointment history** tab with a timeline chart showing past outcomes alongside predicted risk scores
- **Analytics** tab with breakdowns by appointment type, day of week, exam week, time slot, and reminder usage
- **Live prediction** tab where staff can enter a new appointment and get a risk score, tier label, recommended action, and the key factors behind the prediction

---

## Team

- Abhishek Rithik Origanti
- Ajaykumar Balakannan
- Arunbh Yashaswi

**Supervisor:** Jeremy Ian Lightner
**Advisor:** Armin Mehrabian
**Course:** DATA759 | University of Maryland, College Park
