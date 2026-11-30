import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)




# =========================================================
# KONFIGURASI HALAMAN
# =========================================================



st.set_page_config(
    page_title="Dry Bean ML",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PENGATURAN TAMPILAN
# =========================================================
st.markdown("""
<style>
/* Latar utama dibuat sedikit lebih gelap agar nyaman dilihat */
.stApp {
    background-color: #E9EEF5;
    color: #1F2937;
}

/* Judul dan teks umum */
h1, h2, h3, h4 {
    color: #172B4D !important;
}
p, li, label {
    color: #334155 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #DCE6F2;
}
section[data-testid="stSidebar"] * {
    color: #1F2937 !important;
}

/* Kartu statistik */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #C8D6E8;
}
[data-testid="stMetricValue"] {
    color: #172B4D !important;
}
[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

/* Kartu alur pengerjaan: kontras tinggi */
.workflow-card {
    background-color: #D7E4F2;
    border: 1px solid #AFC4DC;
    border-left: 5px solid #315B85;
    border-radius: 12px;
    padding: 18px;
    min-height: 126px;
    color: #172B4D !important;
}
.workflow-card h4 {
    color: #17365D !important;
    margin: 0 0 12px 0;
    font-size: 1.05rem;
}
.workflow-card p {
    color: #334155 !important;
    margin: 0;
    line-height: 1.55;
}

/* Kotak hasil prediksi: latar hijau pastel dengan teks kontras */
.prediction-result {
    background-color: #D1FAE5;
    border: 1px solid #6EE7B7;
    border-left: 5px solid #059669;
    border-radius: 10px;
    padding: 16px 20px;
    color: #064E3B !important;
    font-weight: 600;
    margin: 12px 0 20px 0;
}
.prediction-result p {
    color: #064E3B !important;
    margin: 0;
}

/* Kartu anggota kelompok */
.member-card {
    background-color: #FFFFFF;
    border: 1px solid #C8D6E8;
    border-radius: 10px;
    padding: 14px 16px;
    min-height: 82px;
}
.member-card .member-name {
    color: #17365D !important;
    font-weight: 700;
    margin-bottom: 5px;
}
.member-card .member-nim {
    color: #475569 !important;
    font-size: 0.92rem;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# KONFIGURASI DATASET
# =========================================================

NAMA_FILE = "Dry_Bean_Dataset.xlsx"
TARGET = "Class"


@st.cache_data
def load_data():
    """Membaca dataset Dry Bean dari file Excel."""

    lokasi_file = Path(__file__).parent / NAMA_FILE

    if not lokasi_file.exists():
        return None

    data = pd.read_excel(lokasi_file)

    return data


data = load_data()


# =========================================================
# PEMERIKSAAN DATA
# =========================================================

if data is None:
    st.error(
        f"File {NAMA_FILE} tidak ditemukan. "
        "Letakkan file Excel satu folder dengan app.py."
    )
    st.stop()

if TARGET not in data.columns:
    st.error(f"Kolom target '{TARGET}' tidak ditemukan.")
    st.stop()

# Mengambil fitur numerik
fitur = data.drop(columns=[TARGET]).select_dtypes(
    include=np.number
).columns.tolist()

# Memisahkan fitur dan target
X = data[fitur].copy()
y = data[TARGET].copy()

# Mengganti nilai tak terhingga menjadi NaN
X = X.replace([np.inf, -np.inf], np.nan)

# Mengisi nilai kosong menggunakan median
X = X.fillna(X.median())

# Menghapus baris yang targetnya kosong
data_model = data.loc[y.notna()].copy()

X = X.loc[y.notna()]
y = y.loc[y.notna()]


# =========================================================
# PEMBAGIAN DATA
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================================================
# FUNGSI MODEL
# DILETAKKAN SEBELUM NAVIGASI IF/ELIF
# =========================================================

@st.cache_resource
def train_models(X_train, y_train):
    """Melatih lima algoritma klasifikasi."""

    models = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                probability=True,
                random_state=42
            ))
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=11,
                weights="distance"
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=42
        )
    }

    hasil_model = {}

    for nama, model in models.items():
        model.fit(X_train, y_train)
        hasil_model[nama] = model

    return hasil_model


# =========================================================
# MELATIH MODEL
# =========================================================

with st.spinner("Menyiapkan model machine learning..."):
    models = train_models(X_train, y_train)


# =========================================================
# EVALUASI MODEL
# =========================================================

@st.cache_data
def evaluate_models(_models, X_test, y_test):
    hasil = []

    for nama, model in _models.items():
        prediksi = model.predict(X_test)

        hasil.append({
            "Algoritma": nama,
            "Accuracy": accuracy_score(y_test, prediksi),
            "Precision": precision_score(
                y_test, prediksi, average="macro",
                zero_division=0
            ),
            "Recall": recall_score(
                y_test, prediksi, average="macro",
                zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, prediksi, average="macro",
                zero_division=0
            )
        })

    return pd.DataFrame(hasil)


hasil_evaluasi = evaluate_models(
    models,
    X_test,
    y_test
)

model_terbaik = hasil_evaluasi.sort_values(
    "F1-Score",
    ascending=False
).iloc[0]

nama_model_terbaik = model_terbaik["Algoritma"]
model_terbaik_obj = models[nama_model_terbaik]


# =========================================================
# SIDEBAR NAVIGASI
# =========================================================

st.sidebar.title("🌱 Dry Bean ML")

st.sidebar.caption(
    "Klasifikasi Multikelas Jenis Kacang menggunakan Machine Learning"
)

menu = st.sidebar.radio(
    "Navigasi",
    [
        "Beranda",
        "Tentang Dataset",
        "Eksplorasi Data (EDA)",
        "Preprocessing",
        "Reduksi Dimensi (PCA)",
        "Modelling & Evaluasi",
        "Prediksi Satu Sampel",
        "Prediksi Massal (CSV)",
        "Kesimpulan & Saran"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Tugas Machine Learning\n"
    "Teknik Informatika\n"
    "Universitas Pamulang"
)


# =========================================================
# 1. BERANDA
# =========================================================

if menu == "Beranda":

    st.title("Klasifikasi Jenis Kacang Dry Bean")

    st.subheader(
        "Implementasi Machine Learning berbasis Streamlit"
    )

    st.write("""
    Website ini menampilkan proses klasifikasi jenis kacang
    berdasarkan karakteristik fisik yang terdapat pada dataset
    Dry Bean. Proses dimulai dari pemahaman dataset, eksplorasi
    data, preprocessing, reduksi dimensi, modelling, evaluasi,
    hingga prediksi jenis kacang.
    """)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Jumlah Data",
            f"{len(data):,}"
        )

    with col2:
        st.metric(
            "Jumlah Fitur",
            len(fitur)
        )

    with col3:
        st.metric(
            "Jumlah Kelas",
            y.nunique()
        )

    with col4:
        st.metric(
            "Model Terbaik",
            nama_model_terbaik
        )

    st.divider()

    st.header("Alur Pengerjaan")

    c1, c2, c3, c4 = st.columns(4)

    alur = [
        ("1. Dataset", "Memahami struktur dan karakteristik data."),
        ("2. EDA & Preprocessing", "Menganalisis data dan menyiapkan fitur."),
        ("3. Reduksi PCA", "Menganalisis pengurangan dimensi fitur."),
        ("4. Modelling", "Membandingkan algoritma klasifikasi.")
    ]

    for kolom, (judul, deskripsi) in zip([c1, c2, c3, c4], alur):
        with kolom:
            st.markdown(
                f'<div class="workflow-card"><h4>{judul}</h4>'
                f'<p>{deskripsi}</p></div>',
                unsafe_allow_html=True
            )

    st.divider()

    st.subheader("Anggota Kelompok")
    st.write("**Kelompok 3**")

    # Ganti teks Nama dan NIM di bawah ini dengan data anggota kelompok.
    anggota_kelompok = [
        {"nama": "Fitra Padilah", "nim": "241011400283"},
        {"nama": "Muhammad Farisan Adzkiya", "nim": "241011402493"},
        {"nama": "Muhammad Sandhika Arvian", "nim": "241011400571"}
    ]

    kolom_anggota = st.columns(3)
    for kolom, anggota in zip(kolom_anggota, anggota_kelompok):
        with kolom:
            st.markdown(
                f'<div class="member-card">'
                f'<div class="member-name">{anggota["nama"]}</div>'
                f'<div class="member-nim">NIM: {anggota["nim"]}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.caption(
        "Program Studi Informatika, "
        "Fakultas Ilmu Komputer, Universitas Pamulang"
    )


# =========================================================
# 2. TENTANG DATASET
# =========================================================

elif menu == "Tentang Dataset":

    st.title("Tentang Dataset")

    st.write("""
    Dataset Dry Bean berisi karakteristik fisik biji kacang.
    Karakteristik tersebut digunakan sebagai fitur untuk
    memprediksi jenis atau kelas kacang.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Baris", f"{len(data):,}")
    col2.metric("Jumlah Fitur Numerik", len(fitur))
    col3.metric("Jumlah Kelas", y.nunique())

    st.subheader("Nama Kelas")

    st.write(sorted(y.unique().tolist()))

    st.subheader("Informasi Dataset")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.subheader("Tipe Data")

    info_df = pd.DataFrame({
        "Nama Kolom": data.columns,
        "Tipe Data": data.dtypes.astype(str),
        "Jumlah Data Kosong": data.isnull().sum().values
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )

    st.subheader("Statistik Deskriptif")

    st.dataframe(
        data[fitur].describe().T,
        use_container_width=True
    )


# =========================================================
# 3. EKSPLORASI DATA
# =========================================================

elif menu == "Eksplorasi Data (EDA)":

    st.title("Eksplorasi Data (EDA)")

    st.write("""
    Exploratory Data Analysis digunakan untuk memahami
    pola, distribusi, dan karakteristik dataset sebelum
    dilakukan pemodelan.
    """)

    st.subheader("Distribusi Kelas Kacang")

    distribusi = y.value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))

    distribusi.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Jenis Kacang")
    ax.set_ylabel("Jumlah Data")
    ax.set_title("Distribusi Kelas Dry Bean")

    plt.xticks(rotation=45)

    st.pyplot(fig)

    st.subheader("Histogram Fitur")

    fitur_pilihan = st.selectbox(
        "Pilih fitur",
        fitur
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    data[fitur_pilihan].hist(
        bins=30,
        ax=ax
    )

    ax.set_title(
        f"Distribusi {fitur_pilihan}"
    )

    ax.set_xlabel(fitur_pilihan)
    ax.set_ylabel("Frekuensi")

    st.pyplot(fig)

    st.subheader("Korelasi Antar Fitur")

    korelasi = data[fitur].corr()

    fig, ax = plt.subplots(figsize=(12, 8))

    gambar = ax.imshow(
        korelasi,
        cmap="coolwarm",
        aspect="auto"
    )

    ax.set_xticks(range(len(fitur)))
    ax.set_yticks(range(len(fitur)))

    ax.set_xticklabels(
        fitur,
        rotation=90,
        fontsize=7
    )

    ax.set_yticklabels(
        fitur,
        fontsize=7
    )

    fig.colorbar(gambar)

    st.pyplot(fig)


# =========================================================
# 4. PREPROCESSING
# =========================================================

elif menu == "Preprocessing":

    st.title("Preprocessing Data")

    st.write("""
    Preprocessing dilakukan untuk memastikan data siap
    digunakan oleh algoritma machine learning.
    """)

    st.subheader("Pemeriksaan Data")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Data Kosong",
        int(data.isnull().sum().sum())
    )

    col2.metric(
        "Data Duplikat",
        int(data.duplicated().sum())
    )

    col3.metric(
        "Data Setelah Persiapan",
        len(X)
    )

    st.subheader("Pembagian Data")

    st.write("""
    Dataset dibagi menjadi:
    - 80% data training
    - 20% data testing

    Pembagian menggunakan stratifikasi agar proporsi
    kelas tetap terjaga.
    """)

    st.metric(
        "Jumlah Data Training",
        len(X_train)
    )

    st.metric(
        "Jumlah Data Testing",
        len(X_test)
    )

    st.subheader("Standardisasi")

    st.write("""
    StandardScaler digunakan pada algoritma SVM,
    KNN, dan Logistic Regression.

    Standardisasi membantu menyamakan skala fitur
    agar fitur dengan nilai besar tidak mendominasi
    proses pembelajaran.
    """)

    st.code("""
X_scaled = StandardScaler().fit_transform(X)
    """, language="python")


# =========================================================
# 5. REDUKSI DIMENSI PCA
# =========================================================

elif menu == "Reduksi Dimensi (PCA)":

    st.title("Reduksi Dimensi menggunakan PCA")

    st.write("""
    Principal Component Analysis (PCA) merupakan teknik
    untuk mereduksi jumlah fitur dengan membentuk
    komponen baru yang mempertahankan variasi data.
    """)

    scaler_pca = StandardScaler()

    X_scaled = scaler_pca.fit_transform(X)

    pca_full = PCA()

    pca_full.fit(X_scaled)

    varians = pca_full.explained_variance_ratio_

    varians_kumulatif = np.cumsum(varians)

    st.subheader("Varians Kumulatif")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        range(1, len(varians_kumulatif) + 1),
        varians_kumulatif,
        marker="o"
    )

    ax.axhline(
        0.90,
        linestyle="--",
        label="90% Varians"
    )

    ax.axhline(
        0.95,
        linestyle="--",
        label="95% Varians"
    )

    ax.set_xlabel("Jumlah Komponen")
    ax.set_ylabel("Varians Kumulatif")
    ax.set_title("Analisis PCA")

    ax.legend()

    st.pyplot(fig)

    jumlah_90 = np.argmax(
        varians_kumulatif >= 0.90
    ) + 1

    jumlah_95 = np.argmax(
        varians_kumulatif >= 0.95
    ) + 1

    col1, col2 = st.columns(2)

    col1.metric(
        "Komponen untuk 90%",
        jumlah_90
    )

    col2.metric(
        "Komponen untuk 95%",
        jumlah_95
    )

    st.subheader("Visualisasi PCA 2 Dimensi")

    pca_2d = PCA(n_components=2)

    X_pca = pca_2d.fit_transform(X_scaled)

    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Class": y.values
    })

    fig, ax = plt.subplots(figsize=(9, 6))

    for kelas in pca_df["Class"].unique():
        bagian = pca_df[
            pca_df["Class"] == kelas
        ]

        ax.scatter(
            bagian["PC1"],
            bagian["PC2"],
            label=kelas,
            alpha=0.6
        )

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend()

    st.pyplot(fig)


# =========================================================
# 6. MODELLING DAN EVALUASI
# =========================================================

elif menu == "Modelling & Evaluasi":

    st.title("Modelling & Evaluasi")

    st.write("""
    Tahap modelling dilakukan dengan membandingkan
    lima algoritma klasifikasi. Evaluasi menggunakan
    Accuracy, Precision, Recall, dan F1-Score.
    """)

    st.subheader("Perbandingan Algoritma")

    st.dataframe(
        hasil_evaluasi.sort_values(
            "F1-Score",
            ascending=False
        ).round(4),
        use_container_width=True
    )

    st.subheader("Grafik F1-Score")

    fig, ax = plt.subplots(figsize=(9, 4))

    hasil_evaluasi.sort_values(
        "F1-Score"
    ).plot(
        x="Algoritma",
        y="F1-Score",
        kind="barh",
        ax=ax,
        legend=False
    )

    ax.set_xlabel("F1-Score")
    ax.set_ylabel("Algoritma")

    st.pyplot(fig)

    st.divider()

    st.subheader("Model Terbaik")

    st.success(
        f"Model terbaik berdasarkan Macro F1-Score: "
        f"{nama_model_terbaik}"
    )

    prediksi_terbaik = model_terbaik_obj.predict(
        X_test
    )

    st.write("**Classification Report**")

    laporan = classification_report(
        y_test,
        prediksi_terbaik,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(laporan).T.round(4),
        use_container_width=True
    )

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        prediksi_terbaik,
        labels=model_terbaik_obj.classes_
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    gambar = ax.imshow(
        cm,
        cmap="Blues"
    )

    ax.set_xticks(
        range(len(model_terbaik_obj.classes_))
    )

    ax.set_yticks(
        range(len(model_terbaik_obj.classes_))
    )

    ax.set_xticklabels(
        model_terbaik_obj.classes_,
        rotation=45
    )

    ax.set_yticklabels(
        model_terbaik_obj.classes_
    )

    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    fig.colorbar(gambar)

    st.pyplot(fig)

    st.divider()

    st.subheader("Optimasi SVM")

    st.write("""
    GridSearchCV digunakan untuk mencari kombinasi
    parameter SVM yang memberikan performa terbaik
    melalui cross-validation.
    """)

    if st.button("Jalankan Optimasi SVM"):

        with st.spinner("Sedang melakukan tuning SVM..."):

            pipeline_svm = Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(
                    kernel="rbf",
                    random_state=42
                ))
            ])

            parameter = {
                "model__C": [1, 10, 100],
                "model__gamma": [
                    "scale",
                    0.01,
                    0.1
                ]
            }

            grid = GridSearchCV(
                pipeline_svm,
                parameter,
                cv=3,
                scoring="f1_macro",
                n_jobs=-1
            )

            grid.fit(
                X_train,
                y_train
            )

            st.success("Optimasi selesai.")

            st.write(
                "Parameter terbaik:",
                grid.best_params_
            )

            st.metric(
                "Best CV Macro F1",
                round(grid.best_score_, 4)
            )

            prediksi_grid = grid.predict(
                X_test
            )

            st.metric(
                "Test Macro F1",
                round(
                    f1_score(
                        y_test,
                        prediksi_grid,
                        average="macro"
                    ),
                    4
                )
            )


# =========================================================
# 7. PREDIKSI SATU SAMPEL
# =========================================================

elif menu == "Prediksi Satu Sampel":

    st.title("Prediksi Satu Sampel")

    st.write("""
    Masukkan karakteristik fisik kacang untuk
    memprediksi kelas Dry Bean.
    """)

    with st.form("form_prediksi"):

        nilai_input = {}

        kolom = st.columns(2)

        for i, nama_fitur in enumerate(fitur):

            with kolom[i % 2]:

                nilai_input[nama_fitur] = st.number_input(
                    nama_fitur,
                    value=float(X[nama_fitur].median()),
                    format="%.6f"
                )

        tombol_prediksi = st.form_submit_button(
            "Prediksi Jenis Kacang"
        )

    if tombol_prediksi:

        # Menampilkan animasi balon ketika tombol prediksi ditekan
        st.balloons()

        input_df = pd.DataFrame(
            [nilai_input],
            columns=fitur
        )

        hasil = model_terbaik_obj.predict(
            input_df
        )[0]

        st.markdown(
            f'<div class="prediction-result">Prediksi jenis kacang: {hasil}</div>',
            unsafe_allow_html=True
        )

        if hasattr(
            model_terbaik_obj,
            "predict_proba"
        ):

            probabilitas = (
                model_terbaik_obj.predict_proba(
                    input_df
                )[0]
            )

            prob_df = pd.DataFrame({
                "Kelas": model_terbaik_obj.classes_,
                "Probabilitas": probabilitas
            })

            st.subheader("Probabilitas Setiap Kelas")

            st.dataframe(
                prob_df.sort_values(
                    "Probabilitas",
                    ascending=False
                ).round(4),
                use_container_width=True
            )


# =========================================================
# 8. PREDIKSI MASSAL CSV
# =========================================================

elif menu == "Prediksi Massal (CSV)":

    st.title("Prediksi Massal menggunakan CSV")

    st.write("""
    Unggah file CSV yang berisi karakteristik
    fisik kacang. Kolom fitur harus sesuai
    dengan dataset training.
    """)

    st.subheader("Kolom yang Dibutuhkan")

    st.write(fitur)

    file_csv = st.file_uploader(
        "Unggah file CSV",
        type=["csv"]
    )

    if file_csv is not None:

        csv_data = pd.read_csv(file_csv)

        st.subheader("Data yang Diunggah")

        st.dataframe(
            csv_data.head(),
            use_container_width=True
        )

        kolom_hilang = [
            kolom
            for kolom in fitur
            if kolom not in csv_data.columns
        ]

        if kolom_hilang:

            st.error(
                "Kolom berikut belum tersedia: "
                + ", ".join(kolom_hilang)
            )

        else:

            if st.button("Prediksi Semua Data"):

                input_csv = csv_data[fitur].copy()

                input_csv = input_csv.replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                input_csv = input_csv.fillna(
                    X.median()
                )

                hasil_csv = (
                    model_terbaik_obj.predict(
                        input_csv
                    )
                )

                csv_data["Hasil Prediksi"] = hasil_csv

                st.success(
                    "Prediksi seluruh data berhasil."
                )

                st.dataframe(
                    csv_data,
                    use_container_width=True
                )

                file_hasil = csv_data.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Unduh Hasil Prediksi CSV",
                    data=file_hasil,
                    file_name="hasil_prediksi_drybean.csv",
                    mime="text/csv"
                )


# =========================================================
# 9. KESIMPULAN DAN SARAN
# =========================================================

elif menu == "Kesimpulan & Saran":

    st.title("Kesimpulan & Saran")

    st.header("Kesimpulan")

    st.write(f"""
    1. Dataset Dry Bean memiliki **{len(data):,} data**
       dengan **{len(fitur)} fitur numerik** dan
       **{y.nunique()} kelas**.

    2. Penelitian menggunakan lima algoritma klasifikasi,
       yaitu SVM, KNN, Logistic Regression, Random Forest,
       dan HistGradientBoosting.

    3. Berdasarkan hasil evaluasi pada data testing,
       model dengan Macro F1-Score tertinggi adalah
       **{nama_model_terbaik}**.

    4. PCA digunakan untuk melihat kemungkinan
       pengurangan dimensi fitur dan mempertahankan
       varians data.

    5. Model dapat digunakan untuk memprediksi
       jenis kacang melalui input manual maupun
       file CSV.
    """)

    st.header("Saran")

    st.write("""
    - Menguji model dengan dataset tambahan.
    - Melakukan optimasi parameter pada algoritma lain.
    - Membandingkan hasil PCA dengan fitur asli.
    - Menambahkan visualisasi hasil prediksi.
    - Mengembangkan aplikasi agar dapat digunakan
      oleh pengguna secara lebih luas.
    """)

    st.header("Keterbatasan")

    st.write("""
    - Hasil prediksi bergantung pada kualitas dataset.
    - Model belum tentu memberikan hasil yang sama
      pada data dari sumber berbeda.
    - Nilai evaluasi diperoleh dari pembagian data
      training dan testing yang digunakan.
    """)


# =========================================================
# FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.caption(
    "Dry Bean Classification | Streamlit"
)
