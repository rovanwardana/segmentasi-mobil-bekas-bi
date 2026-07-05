import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import streamlit as st
import pandas as pd
import plotly.express as px
from clustering import load_model_and_scaler, predict_cluster
from preprocessing import FEATURES

st.set_page_config(page_title="Dashboard Segmentasi Nasabah Bank", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv('data/processed/bankchurners_clustered.csv')

@st.cache_resource
def load_model():
    return load_model_and_scaler('models/kmeans_model.pkl', 'models/scaler.pkl')

df = load_data()
model, scaler = load_model()

# Label cluster - SESUAIKAN dengan hasil profiling aktual di notebook 03
cluster_labels = {
    0: "Nasabah Muda - Transaksi Sedang",
    1: "Nasabah Senior - Loyal Jangka Panjang",
    2: "Nasabah Berisiko Tinggi (Churn)",
    3: "Nasabah Transaksi Bernilai Tinggi",
    4: "Nasabah Menengah - Umum",
}
df['Cluster_Label'] = df['Cluster'].map(cluster_labels)

# Sidebar filter
st.sidebar.header("Filter Data")
selected_clusters = st.sidebar.multiselect(
    "Pilih Segmen", options=sorted(df['Cluster'].unique()),
    default=sorted(df['Cluster'].unique()), format_func=lambda x: cluster_labels.get(x, x)
)
selected_income = st.sidebar.multiselect(
    "Kategori Pendapatan", options=df['Income_Category'].unique(),
    default=df['Income_Category'].unique()
)
df_filtered = df[df['Cluster'].isin(selected_clusters) & df['Income_Category'].isin(selected_income)]

# Header & KPI
st.title("Dashboard Segmentasi Nasabah Kartu Kredit")
st.caption("Segmentasi nasabah menggunakan K-Means Clustering untuk mendukung strategi retensi dan pemasaran bank")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Nasabah", f"{len(df_filtered):,}")
col2.metric("Rata-rata Limit Kredit", f"${df_filtered['Credit_Limit'].mean():,.0f}")
col3.metric("Rata-rata Utilisasi", f"{df_filtered['Avg_Utilization_Ratio'].mean()*100:.1f}%")
churn_rate = (df_filtered['Attrition_Flag'] == 'Attrited Customer').mean() * 100
col4.metric("Tingkat Churn", f"{churn_rate:.1f}%")

st.divider()

# Distribusi & churn per segmen
c1, c2 = st.columns(2)
with c1:
    st.subheader("Jumlah Nasabah per Segmen")
    cluster_count = df_filtered['Cluster_Label'].value_counts().reset_index()
    cluster_count.columns = ['Segmen', 'Jumlah']
    st.plotly_chart(px.bar(cluster_count, x='Jumlah', y='Segmen', orientation='h', color='Segmen'), use_container_width=True)

with c2:
    st.subheader("Tingkat Churn per Segmen")
    churn_by_cluster = df_filtered.groupby('Cluster_Label')['Attrition_Flag'].apply(
        lambda x: (x == 'Attrited Customer').mean() * 100
    ).reset_index()
    churn_by_cluster.columns = ['Segmen', 'Persentase Churn']
    st.plotly_chart(px.bar(churn_by_cluster, x='Segmen', y='Persentase Churn', color='Segmen'), use_container_width=True)

# Profil numerik
st.subheader("Rata-rata Karakteristik Tiap Segmen")
profil = df_filtered.groupby('Cluster_Label')[FEATURES].mean().round(1)
st.dataframe(profil, use_container_width=True)

# Scatter interaktif
st.subheader("Visualisasi Sebaran Nasabah")
x_axis = st.selectbox("Sumbu X", FEATURES, index=FEATURES.index('Credit_Limit'))
y_axis = st.selectbox("Sumbu Y", FEATURES, index=FEATURES.index('Avg_Utilization_Ratio'))
fig3 = px.scatter(df_filtered, x=x_axis, y=y_axis, color='Cluster_Label',
                   hover_data=['Customer_Age', 'Income_Category', 'Card_Category'], opacity=0.6)
st.plotly_chart(fig3, use_container_width=True)

# Simulasi prediksi nasabah baru
st.divider()
st.subheader("Simulasi: Prediksi Segmen Nasabah Baru")

with st.form("form_prediksi"):
    colf1, colf2, colf3 = st.columns(3)
    age = colf1.number_input("Usia", min_value=18, max_value=100, value=40)
    months_on_book = colf1.number_input("Lama Jadi Nasabah (bulan)", min_value=1, value=36)
    credit_limit = colf1.number_input("Limit Kredit", min_value=0, value=5000)
    revolving_bal = colf2.number_input("Saldo Berjalan (Revolving Balance)", min_value=0, value=1000)
    utilization = colf2.number_input("Rasio Utilisasi (0-1)", min_value=0.0, max_value=1.0, value=0.3)
    trans_amt = colf2.number_input("Total Nilai Transaksi", min_value=0, value=4000)
    trans_ct = colf3.number_input("Total Jumlah Transaksi", min_value=1, value=60)
    relationship = colf3.number_input("Jumlah Produk yang Dimiliki", min_value=1, max_value=6, value=3)

    submitted = st.form_submit_button("Prediksi Segmen")
    if submitted:
        avg_trans_value = trans_amt / trans_ct
        input_df = pd.DataFrame([{
            'Customer_Age': age, 'Months_on_book': months_on_book, 'Credit_Limit': credit_limit,
            'Total_Revolving_Bal': revolving_bal, 'Avg_Utilization_Ratio': utilization,
            'Total_Trans_Amt': trans_amt, 'Total_Trans_Ct': trans_ct,
            'Total_Relationship_Count': relationship, 'Avg_Trans_Value': avg_trans_value,
        }])[FEATURES]

        pred_cluster = predict_cluster(model, scaler, input_df)[0]
        st.success(f"Nasabah ini diprediksi masuk ke segmen: **{cluster_labels.get(pred_cluster, pred_cluster)}**")