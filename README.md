```markdown
## 📋 Overview
Predicting employee salaries using 3 machine learning models + SHAP explainability

### ✨ Features
- ✅ Synthetic data generation (10,000+ samples)
- ✅ 3 Models: Linear, Random Forest, XGBoost
- ✅ Automated hyperparameter tuning
- ✅ Evaluation: RMSE, MAE, MAPE, R²
- ✅ SHAP explainability
- ✅ Interactive visualizations
- ✅ Streamlit web interface

## 🚀 Quick Start

```bash
# clone
git clone https://github.com/bahar-abn/salary-prediction-explainable.git
cd salary-prediction-explainable

# setup
python -m venv venv
source venv/bin/activate  # Mac/Linux
pip install -r requirements.txt

# run
streamlit run streamlit_app/app.py
```

## 📊 Results

| Model | RMSE | R² | Rank |
|-------|------|-----|------|
| XGBoost | $8,230 | 0.87 | 🥇 |
| Random Forest | $9,450 | 0.82 | 🥈 |
| Linear | $12,300 | 0.71 | 🥉 |
```
