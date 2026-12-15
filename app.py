# Mengimpor library utama untuk web app, pengolahan data, visualisasi, statistik, dan ML
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pickle

# Mengatur judul tab browser, ikon, dan tata letak halaman lebar penuh
st.set_page_config(
    page_title="Wholesale Customers — CRISP-DM, EDA & Prediksi",
    page_icon="📊",
    layout="wide"
)

# Menyelaraskan gaya visual matplotlib dengan tema terang agar grafik menyatu dengan halaman
plt.style.use("default")

# Menyuntikkan CSS kustom untuk mempercantik kartu metrik, banner judul, dan kotak insight pada tema terang
st.markdown("""
<style>
    /* Mengatur jarak atas dan bawah area konten utama */
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
    }
    /* Gaya banner judul utama bergaya terang dan bersih */
    .hero-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #2563EB;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        color: #0F172A;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #475569;
        margin: 0;
    }
    /* Memberi bingkai dan sudut membulat pada st.metric bawaan Streamlit */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 14px 16px;
        border-radius: 12px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    /* Gaya kartu rekomendasi di halaman terakhir */
    .insight-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        border-radius: 12px;
        padding: 16px;
        height: 100%;
    }
    .insight-title {
        font-weight: 700;
        font-size: 1.02rem;
        margin-bottom: 8px;
        color: #0F172A;
    }
    .insight-body {
        font-size: 0.9rem;
        color: #334155;
        line-height: 1.55;
    }
</style>
""", unsafe_allow_html=True)

# Fungsi untuk memuat dataset dengan cache agar aplikasi tetap responsif
@st.cache_data
def load_data():
    # Membaca file CSV dataset Wholesale Customers (440 baris, 8 kolom asli)
    data = pd.read_csv("Wholesale customers data.csv")

    # Dekode kode angka Channel dan Region menjadi label teks sesuai slide CRISP-DM
    channel_map = {1: "Horeca", 2: "Retail"}
    region_map = {1: "Lisbon", 2: "Oporto", 3: "Other"}

    # Menambahkan kolom label tanpa mengubah kolom angka aslinya
    data["Channel_Label"] = data["Channel"].map(channel_map)
    data["Region_Label"] = data["Region"].map(region_map)
    return data

# Fungsi untuk memuat model Random Forest yang sudah dilatih di train_model.py
@st.cache_resource
def load_model():
    # Membuka file model.pkl dalam mode baca biner ("rb")
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

# Memanggil fungsi pemuat dataset dan model
df = load_data()
model = load_model()

# Daftar 6 kategori pengeluaran tahunan (satuan monetary unit / m.u.)
kategori_cols = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]

# Membuat navigasi sidebar di sebelah kiri
st.sidebar.title("🧭 Navigasi CRISP-DM & UAS")
menu = st.sidebar.radio(
    "Pilih tahapan / menu:",
    [
        "1. CRISP-DM & Data Understanding",
        "2. Data Prep, Outlier & Korelasi",
        "3. Evaluation: Channel & Metric",
        "4. Prediksi & Rekomendasi Bisnis"
    ]
)

# Informasi ringkas di sidebar bawah
st.sidebar.divider()
st.sidebar.caption("Dataset: Wholesale Customers (UCI)")
st.sidebar.caption("440 Observasi | 2 Channel | 3 Region | 6 Kategori")

# Menampilkan hero banner judul utama bergaya terang
st.markdown("""
<div class="hero-box">
    <div class="hero-title">📊 Analisis Pelanggan Grosir Wholesale Customers</div>
    <div class="hero-sub">Penerapan CRISP-DM, EDA Standar, Metrik Evaluasi Model, Simulasi Prediksi &amp; Insight Bisnis</div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# HALAMAN 1: CRISP-DM & DATA UNDERSTANDING
# ==========================================
if menu == "1. CRISP-DM & Data Understanding":
    st.header("Tahap 1 & 2: Business Understanding & Data Understanding")
    st.write(
        "Tujuan analisis adalah memahami pola belanja grosir (Horeca vs Retail), memeriksa integritas 440 data, "
        "dan menjadikan temuan statistik sebagai dasar strategi stok serta pemasaran."
    )

    # Menampilkan 4 metrik utama struktur dan kualitas dataset
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Baris", len(df))
    c2.metric("Variabel Utama", 8)
    c3.metric("Missing Value", int(df.isna().sum().sum()))
    c4.metric("Baris Duplikat", int(df.duplicated().sum()))

    # Menampilkan ringkasan 6 tahap CRISP-DM agar selaras dengan slide presentasi
    with st.expander("Lihat Peta 6 Tahapan CRISP-DM (Sesuai Slide)", expanded=False):
        st.markdown("""
- **1. Business Understanding:** Segmentasi pola belanja grosir (Horeca vs Retail) & optimasi stok suplai.
- **2. Data Understanding:** Eksplorasi 440 sampel, five-number summary, skewness, missing value, dan duplikat.
- **3. Data Preparation:** Dekode label `Channel` & `Region`, serta deteksi outlier (IQR & Z-Score).
- **4. Exploratory Modeling:** Analisis matriks korelasi Pearson (linier) dan Spearman (monotonik).
- **5. Evaluation:** Membandingkan perilaku belanja `Horeca` (298) vs `Retail` (142) dan pasangan korelasi kuat.
- **6. Deployment & Insights:** Ekspor ringkasan CSV, rekomendasi strategi bisnis, dan simulasi prediksi channel.
        """)

    # Menampilkan komposisi pelanggan berdasarkan Channel dan Region
    col_ch, col_rg = st.columns(2)
    with col_ch:
        st.subheader("Komposisi Channel (Setelah Dekode)")
        # Menghitung jumlah pelanggan tiap Channel_Label
        ch_counts = df["Channel_Label"].value_counts().rename("Jumlah Pelanggan")
        st.dataframe(ch_counts, use_container_width=True)
    with col_rg:
        st.subheader("Komposisi Region (Setelah Dekode)")
        # Menghitung jumlah pelanggan tiap Region_Label
        rg_counts = df["Region_Label"].value_counts().rename("Jumlah Pelanggan")
        st.dataframe(rg_counts, use_container_width=True)

    st.subheader("Cuplikan Data (10 Baris Awal)")
    # Menampilkan cuplikan dataset yang sudah ditambahkan kolom label
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistik Deskriptif (Five-Number Summary & Skewness)")
    # Menghitung statistik deskriptif tiap kategori beserta skewness (kemiringan distribusi)
    desc_df = df[kategori_cols].describe().T[["min", "25%", "50%", "75%", "max", "mean", "std"]].copy()
    desc_df.rename(columns={"25%": "Q1", "50%": "Median", "75%": "Q3"}, inplace=True)
    desc_df["Skewness"] = df[kategori_cols].skew()
    st.dataframe(desc_df.round(2), use_container_width=True)

    # Tombol unduh CSV statistik deskriptif
    st.download_button(
        label="⬇️ Unduh statistik_deskriptif.csv",
        data=desc_df.round(2).to_csv(index=True).encode("utf-8"),
        file_name="statistik_deskriptif.csv",
        mime="text/csv"
    )

    st.subheader("Rata-Rata Pengeluaran Tahunan per Kategori (m.u.)")
    # Menghitung rata-rata pengeluaran tiap kategori untuk seluruh data
    rata_all = df[kategori_cols].mean().sort_values(ascending=False).rename("Rata-Rata (m.u.)")
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    rata_all.plot(kind="bar", ax=ax, color="#2563EB")
    ax.set_title("Rata-Rata Pengeluaran per Kategori Produk (440 Pelanggan)", pad=12)
    ax.set_ylabel("Pengeluaran Tahunan (m.u.)")
    ax.set_xlabel("Kategori Produk")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=25)
    plt.tight_layout()
    st.pyplot(fig)

# ==========================================
# HALAMAN 2: DATA PREP, OUTLIER & KORELASI
# ==========================================
elif menu == "2. Data Prep, Outlier & Korelasi":
    st.header("Tahap 3 & 4: Data Preparation (Outlier) & Korelasi")
    st.write(
        "Outlier diperiksa dengan metode IQR dan Z-Score (|Z| > 3), lalu dipertahankan karena mewakili "
        "pelanggan grosir bervolume besar. Korelasi dihitung memakai Pearson dan Spearman."
    )

    # Menyusun tabel detail outlier sesuai kolom pada slide presentasi
    outlier_list = []
    for col in kategori_cols:
        # Menghitung Q1, Median (Q2), Q3, dan IQR
        q1 = df[col].quantile(0.25)
        median = df[col].quantile(0.50)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        # Menghitung batas bawah dan batas atas pagar IQR (1.5 * IQR)
        batas_bawah = max(0.0, q1 - 1.5 * iqr)
        batas_atas = q3 + 1.5 * iqr
        jml_iqr = int(((df[col] < (q1 - 1.5 * iqr)) | (df[col] > batas_atas)).sum())

        # Menghitung Z-Score dan jumlah data ekstrem dengan |Z| > 3
        std_val = df[col].std(ddof=0)
        z_abs = np.abs((df[col] - df[col].mean()) / std_val) if std_val > 0 else pd.Series(0.0, index=df.index)
        jml_z = int((z_abs > 3).sum())

        # Menambahkan satu baris ringkasan per kategori
        outlier_list.append({
            "Kategori": col,
            "Q1": round(float(q1), 1),
            "Median": round(float(median), 1),
            "Q3": round(float(q3), 1),
            "Batas_Bawah_IQR": round(float(batas_bawah), 1),
            "Batas_Atas_IQR": round(float(batas_atas), 1),
            "Outlier_IQR": jml_iqr,
            "Outlier_Z_gt_3": jml_z,
            "Skewness": round(float(df[col].skew()), 2)
        })

    outlier_df = pd.DataFrame(outlier_list)
    st.subheader("Tabel Ringkasan Outlier & Skewness")
    st.dataframe(outlier_df, use_container_width=True)

    # Tombol unduh CSV ringkasan outlier
    st.download_button(
        label="⬇️ Unduh ringkasan_outlier.csv",
        data=outlier_df.to_csv(index=False).encode("utf-8"),
        file_name="ringkasan_outlier.csv",
        mime="text/csv"
    )

    st.info("💡 Insight Outlier: Skewness positif tinggi pada seluruh kategori menandakan ekor panjang ke kanan (ada pelanggan berbelanja jauh lebih besar dari mayoritas).")

    st.divider()
    st.subheader("Analisis Korelasi Antar Kategori (Pearson vs Spearman)")
    # Memilih metode korelasi sesuai kebutuhan analisis
    metode_kor = st.selectbox("Pilih metode korelasi:", ["Pearson", "Spearman"])

    # Menghitung matriks korelasi sesuai metode yang dipilih
    corr_df = df[kategori_cols].corr(method=metode_kor.lower())

    # Menampilkan heatmap korelasi dengan latar transparan
    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    im = ax.imshow(corr_df.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(kategori_cols)))
    ax.set_yticks(range(len(kategori_cols)))
    ax.set_xticklabels(kategori_cols, rotation=25, ha="right")
    ax.set_yticklabels(kategori_cols)
    for i in range(len(kategori_cols)):
        for j in range(len(kategori_cols)):
            val = corr_df.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="#0F172A", fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Heatmap Korelasi {metode_kor}", pad=12)
    plt.tight_layout()
    st.pyplot(fig)

    # Tombol unduh CSV matriks korelasi
    nama_file_kor = f"korelasi_{metode_kor.lower()}.csv"
    st.download_button(
        label=f"⬇️ Unduh {nama_file_kor}",
        data=corr_df.round(4).to_csv(index=True).encode("utf-8"),
        file_name=nama_file_kor,
        mime="text/csv"
    )

# ==========================================
# HALAMAN 3: EVALUATION: CHANNEL & METRIC
# ==========================================
elif menu == "3. Evaluation: Channel & Metric":
    st.header("Tahap 5: Evaluasi Perbedaan Channel & Metric Model")
    st.write("Membandingkan profil pengeluaran Horeca vs Retail sekaligus menampilkan metrik evaluasi model klasifikasi Channel.")

    st.subheader("Perbandingan Rata-Rata Pengeluaran: Horeca vs Retail")
    # Menghitung rata-rata pengeluaran tiap kategori berdasarkan Channel_Label
    rata_channel = df.groupby("Channel_Label")[kategori_cols].mean()
    st.dataframe(rata_channel.round(1), use_container_width=True)

    # Grafik batang perbandingan rata-rata per kategori antar channel
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    fig1.patch.set_alpha(0.0)
    ax1.set_facecolor("none")
    rata_channel.T.plot(kind="bar", ax=ax1, color=["#2563EB", "#059669"])
    ax1.set_title("Rata-Rata Pengeluaran per Kategori: Horeca vs Retail", pad=12)
    ax1.set_ylabel("Rata-Rata Pengeluaran (m.u.)")
    ax1.set_xlabel("Kategori Produk")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=25)
    plt.tight_layout()
    st.pyplot(fig1)

    st.subheader("Sebaran Pengeluaran per Channel (Boxplot)")
    # Memilih kategori untuk melihat sebaran antar channel secara lebih detail
    pilihan_box = st.selectbox("Pilih kategori untuk boxplot per channel:", kategori_cols)
    fig2, ax2 = plt.subplots(figsize=(7.5, 3.8))
    fig2.patch.set_alpha(0.0)
    ax2.set_facecolor("none")
    channels = ["Horeca", "Retail"]
    box_data = [df[df["Channel_Label"] == ch][pilihan_box].dropna().values for ch in channels]
    bp = ax2.boxplot(box_data, tick_labels=channels, patch_artist=True)
    for patch, warna in zip(bp["boxes"], ["#2563EB", "#059669"]):
        patch.set_facecolor(warna)
        patch.set_alpha(0.75)
    ax2.set_title(f"Boxplot {pilihan_box} Berdasarkan Channel", pad=10)
    ax2.set_xlabel("Channel")
    ax2.set_ylabel("Pengeluaran Tahunan (m.u.)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    st.pyplot(fig2)

    st.divider()
    st.subheader("Metric Evaluasi Model Random Forest (Data Testing 20%)")

    # Menyiapkan fitur (X) dan target (y) dengan random_state & stratify yang konsisten
    X = df[kategori_cols]
    y = df["Channel"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Memprediksi data uji dan menghitung metrik evaluasi utama
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=2)
    rec = recall_score(y_test, y_pred, pos_label=2)
    f1 = f1_score(y_test, y_pred, pos_label=2)

    # Menampilkan 4 metrik evaluasi utama
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.2%}")
    m2.metric("Precision (Retail)", f"{prec:.2%}")
    m3.metric("Recall (Retail)", f"{rec:.2%}")
    m4.metric("F1-Score (Retail)", f"{f1:.2%}")

# ==========================================
# HALAMAN 4: PREDIKSI & REKOMENDASI BISNIS
# ==========================================
elif menu == "4. Prediksi & Rekomendasi Bisnis":
    st.header("Tahap 6: Simulasi Prediksi Channel & Rekomendasi Bisnis")
    st.write("Simulasikan prediksi channel pelanggan baru dan lihat rekomendasi strategi bisnis berdasarkan temuan analisis.")

    st.subheader("Simulasi Prediksi Channel Pelanggan Baru")
    # Form input 6 kategori pengeluaran tahunan dalam 2 kolom
    col_i1, col_i2 = st.columns(2)
    with col_i1:
        fresh = st.number_input("Fresh", min_value=0, value=12000, step=500)
        milk = st.number_input("Milk", min_value=0, value=5000, step=500)
        grocery = st.number_input("Grocery", min_value=0, value=8000, step=500)
    with col_i2:
        frozen = st.number_input("Frozen", min_value=0, value=3000, step=500)
        detergents = st.number_input("Detergents_Paper", min_value=0, value=3000, step=500)
        delicassen = st.number_input("Delicassen", min_value=0, value=1500, step=500)

    # Menjalankan prediksi saat tombol ditekan
    if st.button("🚀 Prediksi Channel", type="primary"):
        # Membuat DataFrame 1 baris sesuai urutan kolom saat training model
        input_df = pd.DataFrame(
            [[fresh, milk, grocery, frozen, detergents, delicassen]],
            columns=kategori_cols
        )

        # Mengambil hasil prediksi kelas (1 = Horeca, 2 = Retail) dan probabilitasnya
        hasil = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0]
        prob_horeca = float(proba[0])
        prob_retail = float(proba[1])

        label_hasil = "Retail" if hasil == 2 else "Horeca"
        st.success(f"Hasil Prediksi: **{label_hasil}** (Kode Channel: {hasil})")

        # Menampilkan probabilitas masing-masing channel
        p1, p2 = st.columns(2)
        with p1:
            st.metric("Probabilitas Horeca", f"{prob_horeca:.1%}")
            st.progress(min(max(prob_horeca, 0.0), 1.0))
        with p2:
            st.metric("Probabilitas Retail", f"{prob_retail:.1%}")
            st.progress(min(max(prob_retail, 0.0), 1.0))

        # Rekomendasi pendekatan singkat berdasarkan hasil prediksi
        if hasil == 1:
            st.info("Rekomendasi Horeca: utamakan ketersediaan **Fresh** dan **Frozen** untuk kebutuhan operasional dapur/usaha.")
        else:
            st.info("Rekomendasi Retail: tawarkan paket **Grocery** + **Detergents_Paper** (dan **Milk**) yang saling berkorelasi kuat.")

    st.divider()
    st.subheader("Rekomendasi Bisnis Utama (Sesuai Slide CRISP-DM)")
    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown("""
        <div class="insight-card">
            <div class="insight-title">1. Bundling Produk Retail</div>
            <div class="insight-body">Paketkan <b>Grocery</b> + <b>Detergents_Paper</b> (dan <b>Milk</b>) karena korelasinya kuat serta dominan pada segmen Retail.</div>
        </div>
        """, unsafe_allow_html=True)
    with b2:
        st.markdown("""
        <div class="insight-card">
            <div class="insight-title">2. Fokus Stok Horeca</div>
            <div class="insight-body">Jaga pasokan <b>Fresh</b> dan <b>Frozen</b> untuk segmen Horeca karena rata-rata pengeluarannya lebih tinggi dibanding Retail.</div>
        </div>
        """, unsafe_allow_html=True)
    with b3:
        st.markdown("""
        <div class="insight-card">
            <div class="insight-title">3. Kelola Pelanggan Besar</div>
            <div class="insight-body">Outlier IQR &amp; Z-Score bukan otomatis error data; pantau khusus karena mewakili pelanggan besar dengan kontribusi belanja tinggi.</div>
        </div>
        """, unsafe_allow_html=True)
