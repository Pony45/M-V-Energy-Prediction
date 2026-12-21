import streamlit as st
import pandas as pd
import plotly.express as px
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. SETUP PAGE & CUSTOM CSS
st.set_page_config(page_title="AI Energy M&V Dashboard", layout="wide")

st.markdown("""
<style>
    /* Background gelap */
    .stApp {
        background-color: #0E1117;
    }
    
    /* Header gradient */
    .main-header {
        background: linear-gradient(90deg, #1f4e79 0%, #2e86ab 50%, #1f4e79 100%);
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(46, 134, 171, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 32px;
        margin: 0;
        font-weight: 700;
    }
    .main-header p {
        color: #B8E0F0;
        font-size: 16px;
        margin: 8px 0 0 0;
    }
    
    /* KPI Cards */
    .kpi-card {
        background-color: #1A1F2E;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #00CC96;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
        margin-bottom: 10px;
    }
    
    /* Metric boxes */
    .metric-box {
        background-color: #1A1F2E;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #2A3447;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }
    .metric-box h4 {
        color: #8B95A5;
        font-size: 13px;
        margin: 0 0 5px 0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-box p {
        color: #FFFFFF;
        font-size: 22px;
        font-weight: 700;
        margin: 0;
    }
    
    /* Student info card */
    .student-card {
        background: linear-gradient(135deg, #1A1F2E 0%, #252B3B 100%);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #2E86AB;
        margin-bottom: 25px;
        text-align: center;
    }
    .student-card p {
        margin: 3px 0;
        color: #FFFFFF;
        font-size: 15px;
    }
    .student-card .name {
        font-size: 18px;
        font-weight: 700;
        color: #00CC96;
    }
    
    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #2E86AB 0%, transparent 100%);
        padding: 12px 20px;
        border-radius: 8px;
        border-left: 5px solid #00CC96;
        margin: 25px 0 15px 0;
    }
    .section-header h2 {
        color: white;
        margin: 0;
        font-size: 22px;
        font-weight: 600;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: #6B7280;
        font-size: 13px;
        border-top: 1px solid #2A3447;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

# 2. HEADER
st.markdown("""
<div class='main-header'>
    <h1>AI Energy Measurement & Verification (M&V)</h1>
    <p>Predicting Energy Saving using IPMVP Option C based on AI Techniques</p>
</div>
""", unsafe_allow_html=True)

# 3. STUDENT INFO
st.markdown("""
<div class='student-card'>
    <p class='name'>Muhamad Zaim Nazif Bin Mukharita</p>
    <p>Matric No: B112310328 | Universiti Teknikal Malaysia Melaka (UTeM)</p>
</div>
""", unsafe_allow_html=True)

# 4. LOAD & PROCESS DATA
@st.cache_data
def load_data():
    df = pd.read_csv('FYP_Real_Behavior_Jul_Nov_Noisy_V3.csv')
    df = df.dropna()
    df['Date'] = pd.to_datetime(df['Date'])
    df['Hour'] = df['Date'].dt.hour
    df['Day_of_Week'] = df['Date'].dt.dayofweek
    df['Is_Weekend'] = df['Day_of_Week'].apply(lambda x: 1 if x >= 5 else 0)
    df['Occupancy'] = df['Occupancy'].map({'Ada Orang': 1, 'Tiada Orang': 0})
    return df

df = load_data()

# 5. SPLIT DATA
baseline_data = df[df['Date'].dt.month < 11]
ecm_data = df[df['Date'].dt.month == 11]
features = ['Temp_C', 'Occupancy', 'Hour', 'Is_Weekend', 'Day_of_Week']

# 6. TRAIN FINAL MODEL
model_xgb = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
model_rf = RandomForestRegressor(n_estimators=100, random_state=42)

model_xgb.fit(baseline_data[features], baseline_data['Total_kWh_Used'])
model_rf.fit(baseline_data[features], baseline_data['Total_kWh_Used'])

# 7. PREDICT BASELINE UNTUK NOVEMBER
ecm_data = ecm_data.copy()
ecm_data['Predicted_Baseline_XGB'] = model_xgb.predict(ecm_data[features])
ecm_data['Predicted_Baseline_RF'] = model_rf.predict(ecm_data[features])

# 8. CALCULATE KPIs
total_actual = ecm_data['Total_kWh_Used'].sum()
total_baseline_xgb = ecm_data['Predicted_Baseline_XGB'].sum()
savings_xgb = total_baseline_xgb - total_actual
savings_pct_xgb = (savings_xgb / total_baseline_xgb) * 100

total_baseline_rf = ecm_data['Predicted_Baseline_RF'].sum()
savings_rf = total_baseline_rf - total_actual
savings_pct_rf = (savings_rf / total_baseline_rf) * 100

# 9. METRIK KETEPATAN
train_chrono = baseline_data[baseline_data['Date'].dt.month.isin([7, 8])]
test_chrono = baseline_data[baseline_data['Date'].dt.month.isin([9, 10])]

X_train_c = train_chrono[features]
y_train_c = train_chrono['Total_kWh_Used']
X_test_c = test_chrono[features]
y_test_c = test_chrono['Total_kWh_Used']

model_xgb_m = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
model_rf_m = RandomForestRegressor(n_estimators=100, random_state=42)
model_xgb_m.fit(X_train_c, y_train_c)
model_rf_m.fit(X_train_c, y_train_c)

pred_xgb_m = model_xgb_m.predict(X_test_c)
pred_rf_m = model_rf_m.predict(X_test_c)

r2_xgb = r2_score(y_test_c, pred_xgb_m)
mae_xgb = mean_absolute_error(y_test_c, pred_xgb_m)
rmse_xgb = np.sqrt(mean_squared_error(y_test_c, pred_xgb_m))

r2_rf = r2_score(y_test_c, pred_rf_m)
mae_rf = mean_absolute_error(y_test_c, pred_rf_m)
rmse_rf = np.sqrt(mean_squared_error(y_test_c, pred_rf_m))

# ==========================================
# BAHAGIAN 1: XGBOOST RESULTS
# ==========================================
st.markdown("""
<div class='section-header'>
    <h2>1. XGBoost Model Results</h2>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"""
    <div class='kpi-card'>
        <h4 style='color:#8B95A5; margin:0; font-size:13px;'>PREDICTED BASELINE (XGB)</h4>
        <p style='color:#FFFFFF; font-size:28px; font-weight:700; margin:5px 0;'>{total_baseline_xgb:.2f} kWh</p>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class='kpi-card'>
        <h4 style='color:#8B95A5; margin:0; font-size:13px;'>ACTUAL USAGE (ECM)</h4>
        <p style='color:#FFFFFF; font-size:28px; font-weight:700; margin:5px 0;'>{total_actual:.2f} kWh</p>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class='kpi-card' style='border-left-color:#00CC96;'>
        <h4 style='color:#8B95A5; margin:0; font-size:13px;'>TOTAL ENERGY SAVINGS (XGB)</h4>
        <p style='color:#00CC96; font-size:28px; font-weight:700; margin:5px 0;'>{savings_xgb:.2f} kWh</p>
        <p style='color:#00CC96; font-size:14px; margin:0;'>+{savings_pct_xgb:.2f}%</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<p style='color:#8B95A5; font-size:14px; margin-top:15px;'>Model Performance Metrics (XGBoost - Chronological 2/2):</p>", unsafe_allow_html=True)
m_col1, m_col2, m_col3 = st.columns(3)
with m_col1:
    st.markdown(f"<div class='metric-box'><h4>R2 SCORE</h4><p>{r2_xgb:.4f}</p></div>", unsafe_allow_html=True)
with m_col2:
    st.markdown(f"<div class='metric-box'><h4>MAE</h4><p>{mae_xgb:.4f} kWh</p></div>", unsafe_allow_html=True)
with m_col3:
    st.markdown(f"<div class='metric-box'><h4>RMSE</h4><p>{rmse_xgb:.4f} kWh</p></div>", unsafe_allow_html=True)

plot_data_xgb = ecm_data.head(168)
fig_xgb = px.line(plot_data_xgb, x='Date', y=['Total_kWh_Used', 'Predicted_Baseline_XGB'],
              labels={'value': 'Energy (kWh)', 'variable': 'Legend'},
              title="Baseline vs Actual Usage (XGBoost - First 7 Days of Nov)",
              color_discrete_sequence=['#00CC96', '#EF553B'])
fig_xgb.update_traces(mode='lines')
fig_xgb.update_layout(
    legend_title_text='',
    plot_bgcolor='#1A1F2E',
    paper_bgcolor='#1A1F2E',
    font=dict(color='#FFFFFF'),
    xaxis=dict(
        rangeslider=dict(visible=True),
        rangeselector=dict(
            buttons=list([
                dict(count=1, label="1 Day", step="day", stepmode="backward"),
                dict(count=3, label="3 Days", step="day", stepmode="backward"),
                dict(count=7, label="7 Days", step="day", stepmode="backward"),
                dict(step="all", label="All")
            ])
        )
    )
)
st.plotly_chart(fig_xgb, use_container_width=True)

# ==========================================
# BAHAGIAN 2: RANDOM FOREST RESULTS
# ==========================================
st.markdown("""
<div class='section-header' style='background: linear-gradient(90deg, #AB63FA 0%, transparent 100%);'>
    <h2>2. Random Forest Model Results</h2>
</div>
""", unsafe_allow_html=True)

col1_rf, col2_rf, col3_rf = st.columns(3)
with col1_rf:
    st.markdown(f"""
    <div class='kpi-card' style='border-left-color:#AB63FA;'>
        <h4 style='color:#8B95A5; margin:0; font-size:13px;'>PREDICTED BASELINE (RF)</h4>
        <p style='color:#FFFFFF; font-size:28px; font-weight:700; margin:5px 0;'>{total_baseline_rf:.2f} kWh</p>
    </div>
    """, unsafe_allow_html=True)
with col2_rf:
    st.markdown(f"""
    <div class='kpi-card' style='border-left-color:#AB63FA;'>
        <h4 style='color:#8B95A5; margin:0; font-size:13px;'>ACTUAL USAGE (ECM)</h4>
        <p style='color:#FFFFFF; font-size:28px; font-weight:700; margin:5px 0;'>{total_actual:.2f} kWh</p>
    </div>
    """, unsafe_allow_html=True)
with col3_rf:
    st.markdown(f"""
    <div class='kpi-card' style='border-left-color:#00CC96;'>
        <h4 style='color:#8B95A5; margin:0; font-size:13px;'>TOTAL ENERGY SAVINGS (RF)</h4>
        <p style='color:#00CC96; font-size:28px; font-weight:700; margin:5px 0;'>{savings_rf:.2f} kWh</p>
        <p style='color:#00CC96; font-size:14px; margin:0;'>+{savings_pct_rf:.2f}%</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<p style='color:#8B95A5; font-size:14px; margin-top:15px;'>Model Performance Metrics (Random Forest - Chronological 2/2):</p>", unsafe_allow_html=True)
m_col1_rf, m_col2_rf, m_col3_rf = st.columns(3)
with m_col1_rf:
    st.markdown(f"<div class='metric-box'><h4>R2 SCORE</h4><p>{r2_rf:.4f}</p></div>", unsafe_allow_html=True)
with m_col2_rf:
    st.markdown(f"<div class='metric-box'><h4>MAE</h4><p>{mae_rf:.4f} kWh</p></div>", unsafe_allow_html=True)
with m_col3_rf:
    st.markdown(f"<div class='metric-box'><h4>RMSE</h4><p>{rmse_rf:.4f} kWh</p></div>", unsafe_allow_html=True)

plot_data_rf = ecm_data.head(168)
fig_rf = px.line(plot_data_rf, x='Date', y=['Total_kWh_Used', 'Predicted_Baseline_RF'],
              labels={'value': 'Energy (kWh)', 'variable': 'Legend'},
              title="Baseline vs Actual Usage (Random Forest - First 7 Days of Nov)",
              color_discrete_sequence=['#00CC96', '#AB63FA'])
fig_rf.update_traces(mode='lines')
fig_rf.update_layout(
    legend_title_text='',
    plot_bgcolor='#1A1F2E',
    paper_bgcolor='#1A1F2E',
    font=dict(color='#FFFFFF'),
    xaxis=dict(
        rangeslider=dict(visible=True),
        rangeselector=dict(
            buttons=list([
                dict(count=1, label="1 Day", step="day", stepmode="backward"),
                dict(count=3, label="3 Days", step="day", stepmode="backward"),
                dict(count=7, label="7 Days", step="day", stepmode="backward"),
                dict(step="all", label="All")
            ])
        )
    )
)
st.plotly_chart(fig_rf, use_container_width=True)

# FOOTER
st.markdown("""
<div class='footer'>
    <p>AI-M&V Framework | IPMVP Option C | XGBoost & Random Forest</p>
    <p>Bachelor Degree Project (PSM 2) - Universiti Teknikal Malaysia Melaka (UTeM)</p>
</div>
""", unsafe_allow_html=True)
