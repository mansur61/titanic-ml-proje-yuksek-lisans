
import streamlit as st

from utils.data_loader import load_data

from src import (
    week01_data_understanding,
    week02_statistics,
    week03_preprocessing,
    week04_transformations,
    week05_eda,
    week06_correlation,
    week07_features_pca,
    week08_training_preparation,
    week09_gradient_descent,
    week10_model_training,
    week11_evaluation,
    week12_hypothesis_testing,
    week13_prediction,
    academic_dashboard,
    project_documents,
    external_dashboard,
)


# ==========================================
# SAYFA YAPILANDIRMASI
# ==========================================

st.set_page_config(
    page_title="Titanic ML Project",
    page_icon="🚢",
    layout="wide"
)


# ==========================================
# VERİ SETİNİN YÜKLENMESİ
# ==========================================

@st.cache_data
def get_data():

    return load_data("train.csv")


df = get_data()


# ==========================================
# DERSLER VE PROJE MODÜLLERİ
# ==========================================

weeks = {

    "Hafta 01 — Veri Setini Tanıma":
        week01_data_understanding,

    "Hafta 02 — Tanımlayıcı İstatistik":
        week02_statistics,

    "Hafta 03 — Veri Ön İşleme":
        week03_preprocessing,

    "Hafta 04 — Veri Dönüşümleri":
        week04_transformations,

    "Hafta 05 — EDA":
        week05_eda,

    "Hafta 06 — Korelasyon ve Kovaryans":
        week06_correlation,

    "Hafta 07 — Feature Engineering, Selection ve PCA":
        week07_features_pca,

    "Hafta 08 — Eğitim Verisinin Hazırlanması":
        week08_training_preparation,

    "Hafta 09 — Linear Regression ve Gradient Descent":
        week09_gradient_descent,

    "Hafta 10 — Logistic Regression ve Model Eğitimi":
        week10_model_training,

    "Hafta 11 — Model Değerlendirme":
        week11_evaluation,

    "Hafta 12 — Hipotez Testleri":
        week12_hypothesis_testing,

    "Hafta 13 — Nihai Model ve Tahmin":
        week13_prediction,

    "Akademik Performans Deneyleri":
        academic_dashboard,

    "Harici Test — Model Karşılaştırması":
        external_dashboard,

    "Makale ve Sunumlar":
        project_documents,
}


# ==========================================
# SOL MENÜ
# ==========================================

st.sidebar.title(
    "🚢 Titanic ML Project"
)

selected = st.sidebar.radio(
    "Ders Seçiniz",
    list(weeks)
)

st.sidebar.progress(1.0)

st.sidebar.caption(
    "13/13 ders içeriği hazırlandı"
)

st.sidebar.write(
    f"Gözlem: {df.shape[0]} | "
    f"Sütun: {df.shape[1]}"
)


# ==========================================
# SEÇİLEN MODÜLÜN ÇALIŞTIRILMASI
# ==========================================

weeks[selected].render(df)
