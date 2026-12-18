from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ==========================================
# 1. PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="EduInsight AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PREMIUM DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 10% 5%, #292052 0%, transparent 30%),
        linear-gradient(135deg, #090D1D, #11172B, #101B32);
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #19152F, #101B32);
    border-right: 1px solid #38345E;
}

h1 {
    color: #C4B5FD !important;
    font-weight: 850 !important;
}

h2 {
    color: #67E8F9 !important;
    font-weight: 750 !important;
}

h3 {
    color: #DDD6FE !important;
}

p {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #29234F, #1D3A5C);
    padding: 22px;
    border-radius: 18px;
    border: 1px solid rgba(167,139,250,0.45);
    box-shadow: 0 8px 25px rgba(0,0,0,0.25);
    transition: 0.3s;
}

[data-testid="stMetric"]:hover {
    border-color: #22D3EE;
    transform: translateY(-3px);
}

[data-testid="stMetricLabel"] {
    color: #C4B5FD !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
    font-weight: 800;
}

[data-testid="stPlotlyChart"] {
    background: rgba(30,41,70,0.45);
    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 18px;
    padding: 10px;
}

.stButton button,
.stDownloadButton button {
    background: linear-gradient(90deg,#7C3AED,#0891B2);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
}

[data-baseweb="select"] > div {
    background-color: #222443;
    border-radius: 10px;
}

[data-testid="stTextInput"] input {
    background-color: #222443;
    color: white;
    border-radius: 10px;
}

hr {
    border-color: rgba(167,139,250,0.25);
}

</style>
""", unsafe_allow_html=True)

px.defaults.template = "plotly_dark"

COLORS = [
    "#A78BFA",
    "#22D3EE",
    "#F472B6",
    "#FBBF24",
    "#34D399"
]

# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    math_df = pd.read_csv("student-mat.csv", sep=";")
    por_df = pd.read_csv("student-por.csv", sep=";")

    math_df["Subject"] = "Mathematics"
    por_df["Subject"] = "Portuguese"

    df = pd.concat(
        [math_df, por_df],
        ignore_index=True
    )

    duplicate_count = int(df.duplicated().sum())

    return df, duplicate_count


try:
    df, original_duplicates = load_data()

except FileNotFoundError:
    st.error("Dataset files are missing. Check your project folder.")
    st.stop()


# ==========================================
# AI ENGINE - RANDOM FOREST
# ==========================================

@st.cache_resource
def train_ai_model(data):

    # Select input features
    features = [
        "school", "sex", "age", "address", "famsize",
        "Pstatus", "Medu", "Fedu", "studytime",
        "failures", "schoolsup", "famsup", "paid",
        "activities", "higher", "internet", "romantic",
        "absences", "G1", "G2", "Subject"
    ]

    X = data[features]
    y = data["G3"]

    # Identify categorical and numerical columns
    categorical = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Preprocess data
    preprocessor = ColumnTransformer([
        ("categorical",
         OneHotEncoder(handle_unknown="ignore"),
         categorical),

        ("numerical", "passthrough", numerical)
    ])

    # Random Forest model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            random_state=42
        ))
    ])

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # Train
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return model, X_test, y_test, predictions, mae, rmse, r2


try:
    ai_model, X_test, y_test, predictions, mae, rmse, r2 = (
        train_ai_model(df)
    )
except Exception as e:
    st.error(f"AI model training failed: {e}")
    st.stop()



# ==========================================
# 4. PREMIUM HERO HEADER - FIXED
# ==========================================

hero_html = """
<div style="background:linear-gradient(120deg,#312064,#243B70,#075985);padding:35px;border-radius:22px;border:1px solid #6256A5;margin-bottom:25px;box-shadow:0 12px 35px rgba(0,0,0,.3);">

<div style="color:#67E8F9;font-size:13px;font-weight:bold;letter-spacing:3px;">
SMART EDUCATION ANALYTICS
</div>

<h1 style="color:white !important;font-size:43px;margin:12px 0;">
🎓 EduInsight AI
</h1>

<p style="font-size:17px;color:#E0E7FF;">
Transform student data into meaningful academic insights.
</p>

<div style="margin-top:20px;">
<span style="background:#43317B;color:#DDD6FE;padding:9px 15px;border-radius:20px;font-size:12px;">
✦ DATA ANALYTICS
</span>

<span style="background:#164E63;color:#A5F3FC;padding:9px 15px;border-radius:20px;font-size:12px;margin-left:10px;">
✦ MACHINE LEARNING READY
</span>
</div>

</div>
"""

st.markdown(hero_html, unsafe_allow_html=True)

st.caption(
    "Explore academic performance, learning patterns and student insights."
)

st.divider()



# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.markdown("""
<div style="text-align:center;padding:15px;">
    <div style="font-size:42px;">🎓</div>
    <h2 style="color:#C4B5FD !important;">EduInsight AI</h2>
    <p style="font-size:12px;">STUDENT ANALYTICS PLATFORM</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.subheader("🔍 Dashboard Filters")

subject = st.sidebar.selectbox(
    "Choose Subject",
    ["All Subjects", "Mathematics", "Portuguese"]
)

school = st.sidebar.selectbox(
    "Choose School",
    ["All Schools"] + sorted(df["school"].unique().tolist())
)

gender = st.sidebar.selectbox(
    "Choose Gender",
    ["All", "F", "M"]
)

st.sidebar.divider()

st.sidebar.markdown("### 📊 Dataset Information")
st.sidebar.write("Subjects: Mathematics & Portuguese")
st.sidebar.write(f"Total subject records: {len(df):,}")

# ==========================================
# 6. FILTER DATA
# ==========================================

filtered_df = df.copy()

if subject != "All Subjects":
    filtered_df = filtered_df[
        filtered_df["Subject"] == subject
    ]

if school != "All Schools":
    filtered_df = filtered_df[
        filtered_df["school"] == school
    ]

if gender != "All":
    filtered_df = filtered_df[
        filtered_df["sex"] == gender
    ]

if filtered_df.empty:
    st.warning("No records found. Change your filters.")
    st.stop()

# ==========================================
# 7. KPI DASHBOARD
# ==========================================

st.header("📌 Academic Overview")

total_records = len(filtered_df)

average_grade = filtered_df["G3"].mean()

pass_rate = filtered_df["G3"].ge(10).mean() * 100

below_pass = filtered_df["G3"].lt(10).sum()

highest_grade = filtered_df["G3"].max()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "👨‍🎓 Student Records",
    f"{total_records:,}"
)

c2.metric(
    "📊 Average Grade",
    f"{average_grade:.2f}/20"
)

c3.metric(
    "✅ Pass Rate",
    f"{pass_rate:.1f}%"
)

c4.metric(
    "🏆 Highest Grade",
    f"{highest_grade}/20"
)

st.caption(
    f"{below_pass:,} subject records are below the defined pass mark of 10/20. "
    "These are subject records, not necessarily unique students."
)

st.divider()

# ==========================================
# 8. PERFORMANCE ANALYTICS
# ==========================================

st.header("📈 Academic Performance Analytics")

col1, col2 = st.columns(2)

with col1:

    grade_chart = px.histogram(
        filtered_df,
        x="G3",
        nbins=20,
        title="🎯 Final Grade Distribution",
        color_discrete_sequence=["#A78BFA"],
        labels={
            "G3": "Final Grade",
            "count": "Student Records"
        }
    )

    grade_chart.update_layout(
        xaxis_title="Final Grade (0-20)",
        yaxis_title="Number of Records",
        bargap=0.12
    )

    st.plotly_chart(
        grade_chart,
        use_container_width=True
    )

with col2:

    subject_data = (
        filtered_df.groupby("Subject")["G3"]
        .mean()
        .reset_index()
    )

    subject_chart = px.bar(
        subject_data,
        x="Subject",
        y="G3",
        color="Subject",
        title="📚 Subject Performance Comparison",
        text_auto=".2f",
        color_discrete_sequence=["#22D3EE", "#A78BFA"]
    )

    subject_chart.update_layout(
        xaxis_title="Subject",
        yaxis_title="Average Grade",
        showlegend=False
    )

    st.plotly_chart(
        subject_chart,
        use_container_width=True
    )

# ==========================================
# 9. STUDY HABITS
# ==========================================

st.header("📚 Learning Behaviour Analysis")

col1, col2 = st.columns(2)

with col1:

    study_data = (
        filtered_df.groupby("studytime")["G3"]
        .mean()
        .reset_index()
    )

    study_data["Study Time"] = study_data["studytime"].map({
        1: "Below 2 hours",
        2: "2 to 5 hours",
        3: "5 to 10 hours",
        4: "Above 10 hours"
    })

    study_chart = px.bar(
        study_data,
        x="Study Time",
        y="G3",
        color="G3",
        title="⏰ Study Time vs Average Grade",
        color_continuous_scale="Plasma",
        text_auto=".2f"
    )

    study_chart.update_layout(
        xaxis_title="Weekly Study Time",
        yaxis_title="Average Grade"
    )

    st.plotly_chart(
        study_chart,
        use_container_width=True
    )

with col2:

    absence_chart = px.scatter(
        filtered_df,
        x="absences",
        y="G3",
        color="Subject",
        title="📉 Attendance & Academic Performance",
        hover_data=["studytime", "failures"],
        color_discrete_sequence=["#22D3EE", "#F472B6"]
    )

    absence_chart.update_layout(
        xaxis_title="Number of Absences",
        yaxis_title="Final Grade"
    )

    st.plotly_chart(
        absence_chart,
        use_container_width=True
    )

# ==========================================
# 10. PERFORMANCE INSIGHTS
# ==========================================

st.divider()

st.header("💡 Academic Insights")

best_study = study_data.loc[
    study_data["G3"].idxmax()
]

worst_study = study_data.loc[
    study_data["G3"].idxmin()
]

insight1, insight2 = st.columns(2)

with insight1:
    st.info(
        f"📖 Highest average grade among study-time groups: "
        f"{best_study['Study Time']} "
        f"({best_study['G3']:.2f}/20)."
    )

with insight2:
    st.warning(
        f"📚 Lowest average grade among study-time groups: "
        f"{worst_study['Study Time']} "
        f"({worst_study['G3']:.2f}/20)."
    )

st.caption(
    "These are descriptive patterns in the selected dataset, "
    "not proof that study time causes a particular grade."
)



# ==========================================
# AI MODEL PERFORMANCE
# ==========================================

st.divider()

st.header("🤖 AI Model Performance")

st.caption(
    "Random Forest Regression – predicting student final grades."
)

m1, m2, m3 = st.columns(3)

m1.metric("Mean Absolute Error", f"{mae:.2f}")
m2.metric("Root Mean Squared Error", f"{rmse:.2f}")
m3.metric("R² Score", f"{r2:.3f}")

# Actual vs Predicted

comparison = pd.DataFrame({
    "Actual Grade": y_test,
    "Predicted Grade": predictions
})

prediction_chart = px.scatter(
    comparison,
    x="Actual Grade",
    y="Predicted Grade",
    title="Actual vs Predicted Student Grades",
    color_discrete_sequence=["#22D3EE"]
)

prediction_chart.add_shape(
    type="line",
    x0=0, y0=0,
    x1=20, y1=20,
    line=dict(color="#F472B6", dash="dash")
)

st.plotly_chart(
    prediction_chart,
    use_container_width=True
)

# ==========================================
# 11. AI STUDENT GRADE PREDICTION STUDIO
# ==========================================

st.divider()

st.header("🔮 AI Student Grade Prediction Studio")

st.markdown(
    "Enter student information below and let EduInsight AI "
    "estimate their final academic grade."
)

st.caption("Powered by your trained Random Forest Regression model.")

with st.form("prediction_form"):

    st.subheader("👨‍🎓 Student Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        pred_school = st.selectbox(
            "School",
            sorted(df["school"].unique())
        )

        pred_gender = st.selectbox(
            "Gender",
            ["F", "M"]
        )

        pred_age = st.number_input(
            "Age",
            min_value=15,
            max_value=25,
            value=17
        )

    with c2:
        pred_address = st.selectbox(
            "Address",
            ["U", "R"]
        )

        pred_study = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Below 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "Above 10 hours"
            }[x]
        )

        pred_failures = st.number_input(
            "Previous Failures",
            min_value=0,
            max_value=4,
            value=0
        )

    with c3:
        pred_subject = st.selectbox(
            "Subject",
            ["Mathematics", "Portuguese"]
        )

        pred_absences = st.number_input(
            "Number of Absences",
            min_value=0,
            max_value=100,
            value=2
        )

    st.divider()

    st.subheader("📚 Previous Academic Grades")

    g1, g2 = st.columns(2)

    with g1:
        pred_g1 = st.slider(
            "First Period Grade (G1)",
            0, 20, 10
        )

    with g2:
        pred_g2 = st.slider(
            "Second Period Grade (G2)",
            0, 20, 12
        )

    predict_button = st.form_submit_button(
        "🚀 Predict Final Grade",
        use_container_width=True
    )

if predict_button:

    # Use typical dataset values for other features
    input_data = {
        col: df[col].mode(dropna=True).iloc[0]
        for col in [
            "school", "sex", "age", "address", "famsize",
            "Pstatus", "Medu", "Fedu", "studytime",
            "failures", "schoolsup", "famsup", "paid",
            "activities", "higher", "internet", "romantic",
            "absences", "G1", "G2", "Subject"
        ]
    }

    # Replace values entered by user
    input_data.update({
        "school": pred_school,
        "sex": pred_gender,
        "age": pred_age,
        "address": pred_address,
        "studytime": pred_study,
        "failures": pred_failures,
        "absences": pred_absences,
        "G1": pred_g1,
        "G2": pred_g2,
        "Subject": pred_subject
    })

    input_df = pd.DataFrame([input_data])

    # Generate prediction
    prediction = float(ai_model.predict(input_df)[0])

    prediction = np.clip(prediction, 0, 20)

    st.divider()

    st.subheader("✨ AI Prediction Result")

    result1, result2 = st.columns(2)

    with result1:
        st.metric(
            "Predicted Final Grade",
            f"{prediction:.2f}/20"
        )

    with result2:

        if prediction >= 15:
            category = "Excellent Performance"
        elif prediction >= 10:
            category = "Passing Performance"
        else:
            category = "At-Risk Performance"

        st.metric(
            "Performance Category",
            category
        )

    st.progress(float(prediction / 20))

    if prediction >= 10:
        st.success(
            "🎉 The model predicts a passing final grade."
        )
    else:
        st.warning(
            "⚠️ The model identifies a potential academic risk. "
            "Additional academic support may help."
        )

    st.caption(
        "This is an estimated grade, not a guaranteed result. "
        "Other student details use typical values from the training dataset."
    )


    # ==========================================
    # DOWNLOADABLE STUDENT PDF REPORT
    # ==========================================

    def create_prediction_report():

        buffer = BytesIO()

        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=45,
            leftMargin=45,
            topMargin=45,
            bottomMargin=45
        )

        styles = getSampleStyleSheet()

        story = []

        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            textColor=colors.HexColor("#5936A5"),
            fontSize=23,
            spaceAfter=15
        )

        story.append(
            Paragraph("EDUINSIGHT AI", title_style)
        )

        story.append(
            Paragraph(
                "Student Academic Performance Prediction Report",
                styles["Heading2"]
            )
        )

        story.append(Spacer(1, 20))

        report_data = [
            ["STUDENT INFORMATION", "DETAILS"],
            ["School", pred_school],
            ["Gender", pred_gender],
            ["Age", str(pred_age)],
            ["Subject", pred_subject],
            ["Study Time", str(pred_study)],
            ["Previous Failures", str(pred_failures)],
            ["Absences", str(pred_absences)],
            ["First Period Grade", str(pred_g1)],
            ["Second Period Grade", str(pred_g2)],
            ["Predicted Final Grade", f"{prediction:.2f}/20"],
            ["Performance Category", category],
        ]

        table = Table(
            report_data,
            colWidths=[210, 260]
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#49317B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 1), (-1, -1),
             colors.HexColor("#F1EDFA")),
            ("TEXTCOLOR", (0, 1), (-1, -1),
             colors.HexColor("#202040")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 9),
        ]))

        story.append(table)

        story.append(Spacer(1, 25))

        story.append(
            Paragraph("MACHINE LEARNING EVALUATION",
                      styles["Heading2"])
        )

        story.append(
            Paragraph(
                f"Random Forest MAE: {mae:.3f}<br/>"
                f"Random Forest RMSE: {rmse:.3f}<br/>"
                f"Random Forest R2 Score: {r2:.3f}",
                styles["BodyText"]
            )
        )

        story.append(Spacer(1, 20))

        story.append(
            Paragraph("ACADEMIC RECOMMENDATION",
                      styles["Heading2"])
        )

        if prediction >= 15:
            recommendation = (
                "The predicted performance is strong. "
                "Continue consistent study habits."
            )
        elif prediction >= 10:
            recommendation = (
                "The predicted performance is passing. "
                "Focus on regular revision and improvement."
            )
        else:
            recommendation = (
                "The prediction indicates possible academic risk. "
                "Consider additional practice and academic support."
            )

        story.append(
            Paragraph(recommendation, styles["BodyText"])
        )

        story.append(Spacer(1, 25))

        story.append(
            Paragraph(
                "Disclaimer: This report contains an estimated "
                "grade generated by a machine learning model. "
                "It is not a guaranteed academic result.",
                styles["Italic"]
            )
        )

        doc.build(story)

        buffer.seek(0)

        return buffer.getvalue()

    pdf_file = create_prediction_report()

    st.download_button(
        label="📄 Download Student Prediction Report",
        data=pdf_file,
        file_name="EduInsight_AI_Prediction_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )


# ==========================================
# 12. FEATURE IMPORTANCE
# ==========================================

st.divider()

st.header("🧠 What Influences Student Performance?")

feature_names = ai_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance_values = ai_model.named_steps[
    "regressor"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
}).sort_values(
    "Importance",
    ascending=False
).head(12)

importance_chart = px.bar(
    importance_df.sort_values("Importance"),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 12 Factors Influencing Grade Predictions",
    color="Importance",
    color_continuous_scale="Plasma"
)

st.plotly_chart(
    importance_chart,
    use_container_width=True
)

st.caption(
    "Feature importance indicates how the model uses variables "
    "for prediction. It does not establish causation."
)


# ==========================================
# AI MODEL COMPARISON STUDIO
# ==========================================

st.divider()

st.header("🏆 AI Model Comparison Studio")

st.write(
    "Compare three machine learning algorithms "
    "to identify the best student grade prediction model."
)

features = [
    "school", "sex", "age", "address", "famsize",
    "Pstatus", "Medu", "Fedu", "studytime",
    "failures", "schoolsup", "famsup", "paid",
    "activities", "higher", "internet", "romantic",
    "absences", "G1", "G2", "Subject"
]

X = df[features]
y = df["G3"]

categorical = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical = X.select_dtypes(
    include=["number"]
).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

algorithms = {
    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        random_state=42
    ),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        random_state=42
    ),

    "Linear Regression": LinearRegression()
}

comparison_results = []

for name, algorithm in algorithms.items():

    pipeline = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("categorical",
             OneHotEncoder(handle_unknown="ignore"),
             categorical),

            ("numerical", "passthrough", numerical)
        ])),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)

    model_mae = mean_absolute_error(y_test, pred)

    model_rmse = np.sqrt(
        mean_squared_error(y_test, pred)
    )

    model_r2 = r2_score(y_test, pred)

    comparison_results.append({
        "Model": name,
        "MAE": model_mae,
        "RMSE": model_rmse,
        "R2 Score": model_r2
    })

results_df = pd.DataFrame(comparison_results)

# Best model based on lowest MAE
best_model = results_df.loc[
    results_df["MAE"].idxmin()
]

st.subheader("📊 Model Evaluation Results")

st.dataframe(
    results_df.style.format({
        "MAE": "{:.3f}",
        "RMSE": "{:.3f}",
        "R2 Score": "{:.3f}"
    }),
    use_container_width=True,
    hide_index=True
)

# MAE comparison chart

mae_chart = px.bar(
    results_df,
    x="Model",
    y="MAE",
    color="Model",
    title="Model Comparison - Mean Absolute Error",
    text_auto=".3f",
    color_discrete_sequence=[
        "#A78BFA", "#22D3EE", "#F472B6"
    ]
)

mae_chart.update_layout(
    yaxis_title="Mean Absolute Error (Lower is Better)",
    showlegend=False
)

st.plotly_chart(
    mae_chart,
    use_container_width=True
)

# R2 comparison chart

r2_chart = px.bar(
    results_df,
    x="Model",
    y="R2 Score",
    color="Model",
    title="Model Comparison - R² Score",
    text_auto=".3f",
    color_discrete_sequence=[
        "#A78BFA", "#22D3EE", "#F472B6"
    ]
)

r2_chart.update_layout(
    yaxis_title="R² Score (Higher is Better)",
    showlegend=False
)

st.plotly_chart(
    r2_chart,
    use_container_width=True
)

st.success(
    f"🏆 Best model by MAE: {best_model['Model']} "
    f"(MAE: {best_model['MAE']:.3f})"
)

st.caption(
    "All models use the same 80/20 train-test split. "
    "The best model is selected using the lowest MAE."
)


# ==========================================
# 11. DATA QUALITY
# ==========================================

st.divider()

st.header("🧹 Data Quality Overview")

q1, q2, q3 = st.columns(3)

q1.metric(
    "Missing Values",
    int(filtered_df.isnull().sum().sum())
)

q2.metric(
    "Duplicate Records in Source",
    original_duplicates
)

q3.metric(
    "Dataset Columns",
    len(filtered_df.columns)
)

# ==========================================
# 12. DATA EXPLORER
# ==========================================

st.divider()

st.header("📋 Student Data Explorer")

search = st.text_input(
    "🔎 Search records by school, gender or subject"
)

display_df = filtered_df.copy()

if search:
    mask = display_df.astype(str).apply(
        lambda col: col.str.contains(
            search,
            case=False,
            na=False
        )
    ).any(axis=1)

    display_df = display_df[mask]

st.write(f"Records displayed: {len(display_df):,}")

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

csv = display_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "📥 Download Filtered Dataset",
    data=csv,
    file_name="eduinsight_student_data.csv",
    mime="text/csv"
)

# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:25px;
    background:linear-gradient(90deg,#20183E,#152B48);
    border-radius:18px;
    border:1px solid #45456C;
">
    <h2 style="color:#C4B5FD !important;">
        🎓 EduInsight AI
    </h2>
    <p>
        Turning Student Data into Meaningful Insights
    </p>
    <p style="color:#67E8F9;">
        Python | Pandas | NumPy | Streamlit | Plotly
    </p>
    <p style="font-size:12px;color:#94A3B8;">
        Academic Analytics & Machine Learning Project
    </p>
</div>
""", unsafe_allow_html=True)
