import streamlit as st
import pandas as pd
import plotly.express as px
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

st.set_page_config(page_title="AI Energy M&V Dashboard", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #F5F7FA; }
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px; border-radius: 15px; text-align: center;
        margin-bottom: 25px; box-shadow: 0 6px 20px rgba(102,126,234,0.3);
    }
    .main-header h1 { color: white; font-size: 34px; margin: 0; font-weight: 700; }
    .main-header p { color: #E0E7FF; font-size: 16px; margin: 8px 0 0 0; }
    .student-card {
        background: white; padding: 18px; border-radius: 12px;
        border: 2px solid #667eea; margin-bottom: 25px; text-align: center;
        box-shadow: 0 3px 12px rgba(0,0,0,0.08);
    }
    .student-card .name { font-size: 18px; font-weight: 700; color: #667eea; }
    .kpi-card {
        background: white; padding: 22px; border-radius: 12px;
        border-left: 6px solid #667eea; box-shadow: 0 3px 12px rgba(0,0,0,0.08);
    }
    .kpi-card h4 { color: #64748B; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; margin: 0; }
    .kpi-card p { color: #1E293B; font-size: 30px; font-weight: 700; margin: 8px 0; }
    .metric-box {
        background: white; padding: 16px; border-radius: 10px;
        border: 1px solid #E2E8F0; text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .metric-box h4 { color: #64748B; font-size: 12px; text-transform: uppercase; margin: 0; }
    .metric-box p { color: #1E293B; font-size: 22px; font-weight: 700; margin: 5px 0 0 0; }
    .section-header {
        background: linear-gradient(90deg, #667eea 0%, transparent 100%);
        padding: 12px 20px; border-radius: 8px; border-left: 5px solid #667eea;
        margin: 25px 0 15px 0;
    }
    .section-header h2 { color: #1E293B; margin: 0; font-size: 22px; font-weight: 600; }
    .footer {
        text-align: center; padding: 20px; color: #94A3B8;
        font-size: 13px; border-top: 1px solid #E2E8F0; margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class='main-header'>
    <h1>AI Energy Measurement & Verification (M&V)</h1>
    <p>Predicting Energy Saving using IPMVP Option C based on AI Techniques</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='student-card'>
    <p class='name'>Muhamad Zaim Nazif Bin Mukharita</p>
    <p style='color:#64748B;'>Matric No: B112310328 | Universiti Teknikal Malaysia Melaka (UTeM)</p>
</div>
""", unsafe_allow_html=True)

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
baseline_data = df[df['Date'].dt.month < 11]
ecm_data = df[df['Date'].dt.month == 11]
features = ['Temp_C', 'Occupancy', 'Hour', 'Is_Weekend', 'Day_of_Week']

model_xgb = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
model_xgb.fit(baseline_data[features], baseline_data['Total_kWh_Used'])
model_rf.fit(baseline_data[features], baseline_data['Total_kWh_Used'])

ecm_data = ecm_data.copy()
ecm_data['Predicted_Baseline_XGB'] = model_xgb.predict(ecm_data[features])
ecm_data['Predicted_Baseline_RF'] = model_rf.predict(ecm_data[features])

total_actual = ecm_data['Total_kWh_Used'].sum()
total_baseline_xgb = ecm_data['Predicted_Baseline_XGB'].sum()
savings_xgb = total_baseline_xgb - total_actual
savings_pct_xgb = (savings_xgb / total_baseline_xgb) * 100
total_baseline_rf = ecm_data['Predicted_Baseline_RF'].sum()
savings_rf = total_baseline_rf - total_actual
savings_pct_rf = (savings_rf / total_baseline_rf) * 100

train_chrono = baseline_data[baseline_data['Date'].dt.month.isin([7, 8])]
test_chrono = baseline_data[baseline_data['Date'].dt.month.isin([9, 10])]
X_train_c = train_chrono[features]; y_train_c = train_chrono['Total_kWh_Used']
X_test_c = test_chrono[features]; y_test_c = test_chrono['Total_kWh_Used']

model_xgb_m = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
model_rf_m = RandomForestRegressor(n_estimators=100, random_state=42)
model_xgb_m.fit(X_train_c, y_train_c); model_rf_m.fit(X_train_c, y_train_c)
pred_xgb_m = model_xgb_m.predict(X_test_c); pred_rf_m = model_rf_m.predict(X_test_c)

r2_xgb = r2_score(y_test_c, pred_xgb_m); mae_xgb = mean_absolute_error(y_test_c, pred_xgb_m); rmse_xgb = np.sqrt(mean_squared_error(y_test_c, pred_xgb_m))
r2_rf = r2_score(y_test_c, pred_rf_m); mae_rf = mean_absolute_error(y_test_c, pred_rf_m); rmse_rf = np.sqrt(mean_squared_error(y_test_c, pred_rf_m))

# XGBoost
st.markdown("<div class='section-header'><h2>1. XGBoost Model Results</h2></div>", unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"<div class='kpi-card'><h4>Predicted Baseline (XGB)</h4><p>{total_baseline_xgb:.2f} kWh</p></div>", unsafe_allow_html=True)
with col2:
    st.markdown(f"<div class='kpi-card' style='border-left-color:#F59E0B;'><h4>Actual Usage (ECM)</h4><p>{total_actual:.2f} kWh</p></div>", unsafe_allow_html=True)
with col3:
    st.markdown(f"<div class='kpi-card' style='border-left-color:#10B981;'><h4>Total Energy Savings (XGB)</h4><p style='color:#10B981;'>{savings_xgb:.2f} kWh</p><p style='color:#10B981; font-size:14px;'>+{savings_pct_xgb:.2f}%</p></div>", unsafe_allow_html=True)

st.markdown("<p style='color:#64748B; font-size:14px; margin-top:15px;'>Model Performance Metrics (XGBoost - Chronological 2/2):</p>", unsafe_allow_html=True)
m_col1, m_col2, m_col3 = st.columns(3)
with m_col1:
    st.markdown(f"<div class='metric-box'><h4>R2 Score</h4><p>{r2_xgb:.4f}</p></div>", unsafe_allow_html=True)
with m_col2:
    st.markdown(f"<div class='metric-box'><h4>MAE</h4><p>{mae_xgb:.4f} kWh</p></div>", unsafe_allow_html=True)
with m_col3:
    st.markdown(f"<div class='metric-box'><h4>RMSE</h4><p>{rmse_xgb:.4f} kWh</p></div>", unsafe_allow_html=True)

plot_data_xgb = ecm_data.head(168)
fig_xgb = px.line(plot_data_xgb, x='Date', y=['Total_kWh_Used', 'Predicted_Baseline_XGB'],
              labels={'value': 'Energy (kWh)', 'variable': 'Legend'},
              title="Baseline vs Actual Usage (XGBoost - First 7 Days of Nov)",
              color_discrete_sequence=['#10B981', '#EF4444'])
fig_xgb.update_traces(mode='lines')
fig_xgb.update_layout(legend_title_text='', plot_bgcolor='white', paper_bgcolor='white', font=dict(color='#1E293B'),
    xaxis=dict(rangeslider=dict(visible=True), rangeselector=dict(buttons=list([
        dict(count=1, label="1 Day", step="day", stepmode="backward"),
        dict(count=3, label="3 Days", step="day", stepmode="backward"),
        dict(count=7, label="7 Days", step="day", stepmode="backward"),
        dict(step="all", label="All")]))))
st.plotly_chart(fig_xgb, use_container_width=True)

# Random Forest
st.markdown("<div class='section-header' style='background: linear-gradient(90deg, #764ba2 0%, transparent 100%); border-left-color:#764ba2;'><h2>2. Random Forest Model Results</h2></div>", unsafe_allow_html=True)
col1_rf, col2_rf, col3_rf = st.columns(3)
with col1_rf:
    st.markdown(f"<div class='kpi-card' style='border-left-color:#764ba2;'><h4>Predicted Baseline (RF)</h4><p>{total_baseline_rf:.2f} kWh</p></div>", unsafe_allow_html=True)
with col2_rf:
    st.markdown(f"<div class='kpi-card' style='border-left-color:#F59E0B;'><h4>Actual Usage (ECM)</h4><p>{total_actual:.2f} kWh</p></div>", unsafe_allow_html=True)
with col3_rf:
    st.markdown(f"<div class='kpi-card' style='border-left-color:#10B981;'><h4>Total Energy Savings (RF)</h4><p style='color:#10B981;'>{savings_rf:.2f} kWh</p><p style='color:#10B981; font-size:14px;'>+{savings_pct_rf:.2f}%</p></div>", unsafe_allow_html=True)

st.markdown("<p style='color:#64748B; font-size:14px; margin-top:15px;'>Model Performance Metrics (Random Forest - Chronological 2/2):</p>", unsafe_allow_html=True)
m_col1_rf, m_col2_rf, m_col3_rf = st.columns(3)
with m_col1_rf:
    st.markdown(f"<div class='metric-box'><h4>R2 Score</h4><p>{r2_rf:.4f}</p></div>", unsafe_allow_html=True)
with m_col2_rf:
    st.markdown(f"<div class='metric-box'><h4>MAE</h4><p>{mae_rf:.4f} kWh</p></div>", unsafe_allow_html=True)
with m_col3_rf:
    st.markdown(f"<div class='metric-box'><h4>RMSE</h4><p>{rmse_rf:.4f} kWh</p></div>", unsafe_allow_html=True)

plot_data_rf = ecm_data.head(168)
fig_rf = px.line(plot_data_rf, x='Date', y=['Total_kWh_Used', 'Predicted_Baseline_RF'],
              labels={'value': 'Energy (kWh)', 'variable': 'Legend'},
              title="Baseline vs Actual Usage (Random Forest - First 7 Days of Nov)",
              color_discrete_sequence=['#10B981', '#764ba2'])
fig_rf.update_traces(mode='lines')
fig_rf.update_layout(legend_title_text='', plot_bgcolor='white', paper_bgcolor='white', font=dict(color='#1E293B'),
    xaxis=dict(rangeslider=dict(visible=True), rangeselector=dict(buttons=list([
        dict(count=1, label="1 Day", step="day", stepmode="backward"),
        dict(count=3, label="3 Days", step="day", stepmode="backward"),
        dict(count=7, label="7 Days", step="day", stepmode="backward"),
        dict(step="all", label="All")]))))
st.plotly_chart(fig_rf, use_container_width=True)
