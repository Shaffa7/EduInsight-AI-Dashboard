# EduInsight AI – Student Performance Analytics & Prediction

EduInsight AI is an interactive data analytics dashboard that explores student academic performance and predicts final grades using Machine Learning.

## Features

- Interactive academic performance dashboard
- Student performance analysis and visualizations
- Study habits and attendance insights
- Student data filtering and CSV export
- Random Forest-based final grade prediction
- Model comparison using Random Forest, Decision Tree, and Linear Regression
- Model evaluation using MAE, RMSE, and R²
- Personalized student performance predictions
- Downloadable PDF prediction reports

## Technology Stack

- **Programming:** Python
- **Dashboard:** Streamlit
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Plotly
- **Machine Learning:** Scikit-learn
- **PDF Reports:** ReportLab
- **Dataset:** UCI Student Performance Dataset

## Project Structure

```text
EduInsight-AI/
│
├── app.py
├── student-mat.csv
├── student-por.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Run Locally

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
streamlit run app.py
```

## Machine Learning Evaluation

The project evaluates prediction performance using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Purpose

The goal is to turn student academic data into understandable insights and provide estimated final-grade predictions that can support academic analysis.

**Developed by:** Shaffa Alure


**Link:** https://eduinsight-ai-dashboard-mmuyt3rd8uusuqvxtrignw.streamlit.app/
