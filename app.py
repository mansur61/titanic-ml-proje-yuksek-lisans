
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

}


# ==========================================
# SOL MENÜ
# ==========================================

st.sidebar.title(
    "🚢 Titanic ML Project"
)

selected = st.sidebar.radio(
    "Sunum bölümleri",
    ["Giriş", *weeks],
    label_visibility="collapsed"
)

if selected == "Giriş":
    st.title("Titanic yolcularının hayatta kalma tahmini")
    st.markdown("**Veri Bilimi** · Doç. Dr. Asuman Günay Yıldız")
    st.write(
        "Bir yolcunun yaşı, bilet sınıfı ve aile bilgileri hayatta kalma tahminine "
        "ne kadar katkı sağlar? Bu sunumda aynı yolcu kayıtlarını veri keşfinden "
        "model değerlendirmesine kadar izleyerek bu soruyu inceliyoruz."
    )
    st.subheader("Sunum akışı")
    st.markdown(
        "1. **Veriyi keşfetme · Hafta 1–6** — Yolcu kayıtlarını inceliyor, eksik "
        "yaşları nasıl tamamlayacağımızı araştırıyor ve değişkenler arasındaki ilişkileri görselleştiriyoruz.\n"
        "2. **Modeli kurma · Hafta 7–10** — Aile büyüklüğü gibi özellikler türetiyor, "
        "eğitim verisini hazırlıyor ve sınıflandırıcıları karşılaştırıyoruz.\n"
        "3. **Tahmini değerlendirme · Hafta 11–13** — Modelin hangi yolcularda yanıldığını "
        "inceliyor, farkları istatistiksel olarak değerlendiriyor ve yeni bir yolcu için tahmin üretiyoruz."
    )
    st.caption("Sol menüden bir hafta seçebilir veya deney ve harici test sonuçlarına geçebilirsiniz.")
else:
    weeks[selected].render(df)
