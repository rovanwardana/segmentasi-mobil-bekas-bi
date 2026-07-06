
import sqlite3
import pandas as pd
import numpy as np
import os

CSV_PATH = "data/processed/bankchurners_clustered.csv"
DB_PATH = "data/processed/bank_nasabah.db"

PALETTE = ["#EF4444", "#6366F1", "#10B981", "#3B82F6", "#F59E0B", "#8B5CF6", "#EC4899"]


def auto_label_clusters(profile: pd.DataFrame):
    """Beri nama, ikon, & warna segmen otomatis berdasarkan karakteristik data asli."""
    remaining = list(profile.index)
    labels, colors, icons, deskripsi = {}, {}, {}, {}

    def assign(cid, name, icon, color, desc):
        labels[cid] = name
        icons[cid] = icon
        colors[cid] = color
        deskripsi[cid] = desc
        remaining.remove(cid)

    if remaining:
        c = profile.loc[remaining, "Churn_Rate"].idxmax()
        assign(c, "Risiko Tinggi (Rawan Churn)", "🔴", PALETTE[0],
               "Segmen dengan tingkat churn tertinggi. Prioritas utama program retensi.")
    if remaining:
        c = profile.loc[remaining, "Rata_Limit"].idxmax()
        assign(c, "Premium - Limit Tinggi", "💎", PALETTE[1],
               "Nasabah dengan limit kredit & pendapatan tinggi. Target cross-sell produk premium.")
    if remaining:
        c = profile.loc[remaining, "Rata_Transaksi"].idxmax()
        assign(c, "Transaktor Aktif Bernilai Tinggi", "🟢", PALETTE[2],
               "Frekuensi & nilai transaksi tinggi. Potensial untuk program loyalitas transaksi.")
    if remaining:
        c = profile.loc[remaining, "Churn_Rate"].idxmin()
        assign(c, "Loyal & Stabil", "🔵", PALETTE[3],
               "Tingkat churn sangat rendah, basis nasabah paling stabil.")
    for i, c in enumerate(remaining):
        suffix = "" if len(remaining) == 1 else f" {i+1}"
        assign(c, f"Reguler - Umum{suffix}", "🟡", PALETTE[4 + i % 3],
               "Karakteristik menengah / umum, belum menonjol di satu dimensi tertentu.")

    return labels, icons, colors, deskripsi


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"File tidak ditemukan: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    df["Is_Churn"] = (df["Attrition_Flag"] == "Attrited Customer").astype(int)

    # ID nasabah sintetis (CLIENTNUM asli sudah di-drop saat preprocessing)
    df.insert(0, "Customer_ID", [f"CUST{str(i+1).zfill(6)}" for i in range(len(df))])

    # Profil per cluster (dipakai untuk auto-labelling, sama seperti di dashboard)
    profile = df.groupby("Cluster").agg(
        Jumlah_Nasabah=("Cluster", "size"),
        Churn_Rate=("Is_Churn", lambda x: x.mean() * 100),
        Rata_Limit=("Credit_Limit", "mean"),
        Rata_Transaksi=("Total_Trans_Amt", "mean"),
        Rata_Utilisasi=("Avg_Utilization_Ratio", "mean"),
    )
    labels, icons, colors, deskripsi = auto_label_clusters(profile)

    segmen_df = pd.DataFrame({
        "cluster_id": list(labels.keys()),
        "nama_segmen": [labels[c] for c in labels],
        "ikon": [icons[c] for c in labels],
        "warna": [colors[c] for c in labels],
        "deskripsi": [deskripsi[c] for c in labels],
    }).sort_values("cluster_id").reset_index(drop=True)

    # Susun ulang & beri nama kolom yang rapi untuk tabel nasabah
    nasabah_df = df.rename(columns={"Cluster": "cluster_id"})

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    try:
        segmen_df.to_sql("segmen", conn, index=False, if_exists="replace")
        nasabah_df.to_sql("nasabah", conn, index=False, if_exists="replace")

        cur = conn.cursor()
        cur.execute("CREATE INDEX idx_nasabah_cluster ON nasabah(cluster_id)")
        cur.execute("CREATE INDEX idx_nasabah_income ON nasabah(Income_Category)")
        cur.execute("CREATE INDEX idx_nasabah_card ON nasabah(Card_Category)")
        cur.execute("CREATE INDEX idx_nasabah_age ON nasabah(Customer_Age)")

        # View gabungan nasabah + info segmen, agar dashboard cukup query 1 view
        cur.execute("""
            CREATE VIEW v_nasabah_lengkap AS
            SELECT n.*, s.nama_segmen, s.ikon, s.warna, s.deskripsi
            FROM nasabah n
            LEFT JOIN segmen s ON n.cluster_id = s.cluster_id
        """)

        # View ringkasan profil per segmen (dipakai untuk tab Profil Segmen / KPI)
        cur.execute("""
            CREATE VIEW v_profil_segmen AS
            SELECT
                s.cluster_id, s.nama_segmen, s.ikon, s.warna, s.deskripsi,
                COUNT(n.Customer_ID) AS jumlah_nasabah,
                ROUND(AVG(n.Is_Churn) * 100, 2) AS churn_rate,
                ROUND(AVG(n.Credit_Limit), 0) AS rata_limit,
                ROUND(AVG(n.Total_Revolving_Bal), 0) AS rata_saldo_berjalan,
                ROUND(AVG(n.Avg_Utilization_Ratio) * 100, 2) AS rata_utilisasi_persen,
                ROUND(AVG(n.Total_Trans_Amt), 0) AS rata_nilai_transaksi,
                ROUND(AVG(n.Total_Trans_Ct), 1) AS rata_jumlah_transaksi,
                ROUND(AVG(n.Total_Relationship_Count), 2) AS rata_jumlah_produk,
                ROUND(AVG(n.Customer_Age), 1) AS rata_usia
            FROM nasabah n
            JOIN segmen s ON n.cluster_id = s.cluster_id
            GROUP BY s.cluster_id
        """)

        conn.commit()

        print(f"Database berhasil dibuat: {DB_PATH}")
        print(f"- Tabel 'nasabah'      : {len(nasabah_df):,} baris, {nasabah_df.shape[1]} kolom")
        print(f"- Tabel 'segmen'       : {len(segmen_df)} baris")
        print("- View 'v_nasabah_lengkap' dan 'v_profil_segmen' berhasil dibuat")
        print()
        print(pd.read_sql("SELECT * FROM v_profil_segmen", conn).to_string(index=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()