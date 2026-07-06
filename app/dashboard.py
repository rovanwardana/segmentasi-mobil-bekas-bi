import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import sqlite3
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from clustering import load_model_and_scaler, predict_cluster

# =========================================================
# KONFIGURASI HALAMAN & STYLING
# =========================================================
st.set_page_config(
    page_title="Dashboard Segmentasi Nasabah Bank",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#1E3A8A"
DB_PATH = "data/processed/bank_nasabah.db"

st.markdown(f"""
<style>
    .main {{ background-color: #F8FAFC; }}
    div[data-testid="stMetric"] {{
        background: white; border: 1px solid #E2E8F0; border-radius: 12px;
        padding: 16px 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }}
    div[data-testid="stMetric"] label {{ color: #64748B; font-weight: 600; }}
    h1, h2, h3 {{ color: {PRIMARY}; }}
    .segmen-card {{
        background: white; border-radius: 12px; padding: 18px 20px;
        border-left: 6px solid var(--c); box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        margin-bottom: 14px;
    }}
    .segmen-card h4 {{ margin: 0 0 6px 0; }}
    .segmen-card p {{ margin: 2px 0; color: #475569; font-size: 0.92rem; }}
    .stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
</style>
""", unsafe_allow_html=True)

PX_TEMPLATE = "plotly_white"
MODEL_FEATURES = ["Total_Trans_Amt", "Total_Trans_Ct", "Total_Revolving_Bal", "Credit_Limit"]
PROFILE_FEATURES = [
    "Customer_Age", "Months_on_book", "Credit_Limit", "Total_Revolving_Bal",
    "Avg_Utilization_Ratio", "Total_Trans_Amt", "Total_Trans_Ct",
    "Total_Relationship_Count", "Avg_Trans_Value",
]
FEATURE_LABELS = {
    "Customer_Age": "Usia Nasabah",
    "Months_on_book": "Lama Jadi Nasabah (bulan)",
    "Credit_Limit": "Limit Kredit",
    "Total_Revolving_Bal": "Saldo Berjalan (Revolving)",
    "Avg_Utilization_Ratio": "Rasio Utilisasi",
    "Total_Trans_Amt": "Total Nilai Transaksi",
    "Total_Trans_Ct": "Total Jumlah Transaksi",
    "Total_Relationship_Count": "Jumlah Produk Dimiliki",
    "Avg_Trans_Value": "Rata-rata Nilai per Transaksi",
}

# =========================================================
# KONEKSI & QUERY DATABASE
# =========================================================
def get_connection():
    if not os.path.exists(DB_PATH):
        st.error(
            f"File database tidak ditemukan di `{DB_PATH}`. "
            "Jalankan `python scripts/build_database.py` terlebih dahulu."
        )
        st.stop()
    return sqlite3.connect(DB_PATH, check_same_thread=False)

@st.cache_data
def load_data():
    with get_connection() as conn:
        df = pd.read_sql("SELECT * FROM v_nasabah_lengkap", conn)
    df = df.rename(columns={"nama_segmen": "Segmen", "cluster_id": "Cluster"})
    return df

@st.cache_data
def load_segment_profile():
    with get_connection() as conn:
        prof = pd.read_sql("SELECT * FROM v_profil_segmen", conn)
    return prof.set_index("cluster_id")

@st.cache_resource
def load_model():
    return load_model_and_scaler("models/kmeans_model.pkl", "models/scaler.pkl")

def segment_metadata(profile: pd.DataFrame):
    """Ambil label, ikon, warna, & deskripsi langsung dari database (tabel segmen)."""
    labels = profile["nama_segmen"].to_dict()
    icons = profile["ikon"].to_dict()
    colors = profile["warna"].to_dict()
    descriptions = profile["deskripsi"].to_dict()
    color_map = {labels[c]: colors[c] for c in labels}
    return labels, icons, colors, descriptions, color_map

# =========================================================
# MUAT DATA
# =========================================================
df = load_data()
model, scaler = load_model()
profile = load_segment_profile()
cluster_labels, cluster_icons, cluster_colors, cluster_desc, color_map = segment_metadata(profile)

# =========================================================
# SIDEBAR — FILTER
# =========================================================
st.sidebar.markdown("## 🏦 Filter Dashboard")
st.sidebar.caption("Segmentasi Nasabah Kartu Kredit — K-Means Clustering")
st.sidebar.divider()

segment_options = list(cluster_labels.values())
selected_segments = st.sidebar.multiselect(
    "Segmen Nasabah", options=segment_options, default=segment_options
)
selected_income = st.sidebar.multiselect(
    "Kategori Pendapatan", options=sorted(df["Income_Category"].unique()),
    default=sorted(df["Income_Category"].unique())
)
selected_card = st.sidebar.multiselect(
    "Jenis Kartu", options=sorted(df["Card_Category"].unique()),
    default=sorted(df["Card_Category"].unique())
)
age_min, age_max = int(df["Customer_Age"].min()), int(df["Customer_Age"].max())
age_range = st.sidebar.slider("Rentang Usia", age_min, age_max, (age_min, age_max))

st.sidebar.divider()
if st.sidebar.button("🔄 Reset Filter", use_container_width=True):
    st.rerun()

df_filtered = df[
    df["Segmen"].isin(selected_segments)
    & df["Income_Category"].isin(selected_income)
    & df["Card_Category"].isin(selected_card)
    & df["Customer_Age"].between(*age_range)
]

st.sidebar.download_button(
    "⬇️ Unduh Data Terfilter (CSV)",
    df_filtered.to_csv(index=False).encode("utf-8"),
    file_name="nasabah_terfilter.csv",
    mime="text/csv",
    use_container_width=True,
)

# =========================================================
# HEADER
# =========================================================
st.title("🏦 Dashboard Segmentasi Nasabah Kartu Kredit")
st.caption("Segmentasi nasabah menggunakan K-Means Clustering")

if df_filtered.empty:
    st.warning("Tidak ada data yang cocok dengan filter yang dipilih. Silakan ubah filter di sidebar.")
    st.stop()

# =========================================================
# KPI
# =========================================================
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("👥 Total Nasabah", f"{len(df_filtered):,}")
k2.metric("💳 Rata-rata Limit Kredit", f"${df_filtered['Credit_Limit'].mean():,.0f}")
k3.metric("📊 Rata-rata Utilisasi", f"{df_filtered['Avg_Utilization_Ratio'].mean()*100:.1f}%")
churn_rate = df_filtered["Is_Churn"].mean() * 100
k4.metric("⚠️ Tingkat Churn", f"{churn_rate:.1f}%")
k5.metric("💰 Rata-rata Nilai Transaksi", f"${df_filtered['Total_Trans_Amt'].mean():,.0f}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Ringkasan", "🧬 Profil Segmen", "🔍 Eksplorasi Data", "🎯 Simulasi Prediksi"
])

# ---------------- TAB 1: RINGKASAN ----------------
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Jumlah Nasabah per Segmen")
        cnt = df_filtered["Segmen"].value_counts().reset_index()
        cnt.columns = ["Segmen", "Jumlah"]
        fig = px.bar(
            cnt.sort_values("Jumlah"), x="Jumlah", y="Segmen", orientation="h",
            color="Segmen", color_discrete_map=color_map, template=PX_TEMPLATE, text="Jumlah",
        )
        fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="Jumlah Nasabah")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Tingkat Churn per Segmen")
        churn_seg = df_filtered.groupby("Segmen")["Is_Churn"].mean().mul(100).reset_index()
        churn_seg.columns = ["Segmen", "Persentase Churn"]
        fig = px.bar(
            churn_seg.sort_values("Persentase Churn"), x="Persentase Churn", y="Segmen",
            orientation="h", color="Segmen", color_discrete_map=color_map,
            template=PX_TEMPLATE, text_auto=".1f",
        )
        fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="Persentase Churn (%)")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Distribusi Jenis Kartu")
        fig = px.pie(df_filtered, names="Card_Category", hole=0.5, template=PX_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        st.subheader("Distribusi Kategori Pendapatan")
        fig = px.pie(df_filtered, names="Income_Category", hole=0.5, template=PX_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 2: PROFIL SEGMEN ----------------
with tab2:
    st.subheader("Insight per Segmen")
    n_cols = min(len(cluster_labels), 3)
    cols = st.columns(n_cols)
    order = profile.sort_values("jumlah_nasabah", ascending=False).index
    for i, cid in enumerate(order):
        row = profile.loc[cid]
        with cols[i % n_cols]:
            st.markdown(f"""
            <div class="segmen-card" style="--c:{cluster_colors[cid]}">
                <h4>{cluster_icons[cid]} {cluster_labels[cid]}</h4>
                <p><b>{int(row['jumlah_nasabah']):,}</b> nasabah ({row['jumlah_nasabah']/len(df)*100:.1f}%)</p>
                <p>Churn rate: <b>{row['churn_rate']:.1f}%</b></p>
                <p>Rata-rata limit: <b>${row['rata_limit']:,.0f}</b></p>
                <p style="margin-top:8px; font-style:italic;">{cluster_desc[cid]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.subheader("Rata-rata Karakteristik Tiap Segmen")
    profil_detail = df_filtered.groupby("Segmen")[PROFILE_FEATURES].mean().round(1)
    profil_detail = profil_detail.rename(columns=FEATURE_LABELS)
    st.dataframe(profil_detail.style.background_gradient(cmap="Blues", axis=0), use_container_width=True)

    st.subheader("Perbandingan Profil Antar Segmen (Radar)")
    radar_features = ["Customer_Age", "Credit_Limit", "Total_Trans_Amt", "Total_Trans_Ct",
                       "Avg_Utilization_Ratio", "Total_Relationship_Count"]
    norm = df_filtered.groupby("Segmen")[radar_features].mean()
    norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-9)

    fig = go.Figure()
    for seg in norm.index:
        fig.add_trace(go.Scatterpolar(
            r=norm.loc[seg].values, theta=[FEATURE_LABELS[f] for f in radar_features],
            fill="toself", name=seg, line_color=color_map.get(seg),
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        template=PX_TEMPLATE, showlegend=True, height=480,
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 3: EKSPLORASI DATA ----------------
with tab3:
    st.subheader("Visualisasi Sebaran Nasabah")
    ce1, ce2 = st.columns(2)
    x_axis = ce1.selectbox("Sumbu X", PROFILE_FEATURES, index=PROFILE_FEATURES.index("Credit_Limit"),
                            format_func=lambda x: FEATURE_LABELS.get(x, x))
    y_axis = ce2.selectbox("Sumbu Y", PROFILE_FEATURES, index=PROFILE_FEATURES.index("Avg_Utilization_Ratio"),
                            format_func=lambda x: FEATURE_LABELS.get(x, x))

    fig = px.scatter(
        df_filtered, x=x_axis, y=y_axis, color="Segmen", color_discrete_map=color_map,
        hover_data=["Customer_Age", "Income_Category", "Card_Category"], opacity=0.6,
        template=PX_TEMPLATE, labels=FEATURE_LABELS,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Distribusi Fitur per Segmen")
    feat = st.selectbox("Pilih Fitur", PROFILE_FEATURES, format_func=lambda x: FEATURE_LABELS.get(x, x))
    fig = px.box(
        df_filtered, x="Segmen", y=feat, color="Segmen", color_discrete_map=color_map,
        template=PX_TEMPLATE, labels=FEATURE_LABELS,
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 4: SIMULASI PREDIKSI ----------------
with tab4:
    st.subheader("Prediksi Segmen untuk Nasabah Baru")

    with st.form("form_prediksi"):
        cf1, cf2 = st.columns(2)
        trans_amt = cf1.number_input("Total Nilai Transaksi ($)", min_value=0, value=4000, step=100)
        trans_ct = cf1.number_input("Total Jumlah Transaksi", min_value=1, value=60, step=1)
        revolving_bal = cf2.number_input("Saldo Berjalan / Revolving Balance ($)", min_value=0, value=1000, step=50)
        credit_limit = cf2.number_input("Limit Kredit ($)", min_value=0, value=5000, step=100)

        submitted = st.form_submit_button("🔮 Prediksi Segmen", use_container_width=True)

        if submitted:
            input_df = pd.DataFrame([{
                "Total_Trans_Amt": trans_amt,
                "Total_Trans_Ct": trans_ct,
                "Total_Revolving_Bal": revolving_bal,
                "Credit_Limit": credit_limit,
            }])[MODEL_FEATURES]

            pred_cluster = predict_cluster(model, scaler, input_df)[0]
            label = cluster_labels.get(pred_cluster, pred_cluster)
            icon = cluster_icons.get(pred_cluster, "🔷")
            color = cluster_colors.get(pred_cluster, PRIMARY)
            desc = cluster_desc.get(pred_cluster, "")

            st.markdown(f"""
            <div class="segmen-card" style="--c:{color}">
                <h4>{icon} Segmen Prediksi: {label}</h4>
                <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)