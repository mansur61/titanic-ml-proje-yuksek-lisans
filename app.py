
"""
TITANIC MACHINE LEARNING PROJECT

13 haftalık Makine Öğrenmesi ve Veri Bilimi uygulaması.

Her hafta ayrı Python modülü olarak geliştirilmiştir.

Derslerin ardından kontrollü performans deneyleri,
akademik literatür taraması, sonuç raporu,
PowerPoint sunumu ve sınav hazırlığı yapılacaktır.
"""

import streamlit as st

from utils.data_loader import load_data

from src import week01_data_understanding
from src import week02_statistics
from src import week03_preprocessing
from src import week04_transformations
from src import week05_eda
from src import week06_correlation
from src import week07_features_pca
from src import week08_training_preparation
from src import week09_gradient_descent
from src import week10_model_training
from src import week11_evaluation
from src import week12_hypothesis_testing
from src import week13_prediction


# =====================================================
# STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Titanic Machine Learning Project",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# DATA LOADING
# =====================================================

@st.cache_data
def get_data():

    return load_data("train.csv")


df = get_data()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title(
    "🚢 Titanic ML Project"
)

st.sidebar.caption(
    "Makine Öğrenmesi ve Veri Bilimi"
)

st.sidebar.divider()

weeks = {

    "Hafta 01 — Veri Setini Tanıma":
        week01_data_understanding,

    "Hafta 02 — Tanımlayıcı İstatistik":
        week02_statistics,

    "Hafta 03 — Veri Ön İşleme":
        week03_preprocessing,

    "Hafta 04 — Veri Dönüşümleri":
        week04_transformations,

    "Hafta 05 — Exploratory Data Analysis":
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
        week13_prediction
}

selected_week = st.sidebar.radio(
    "Ders Seçiniz",
    list(weeks.keys())
)


# =====================================================
# COURSE PROGRESS
# =====================================================

st.sidebar.divider()

st.sidebar.subheader(
    "Ders İlerlemesi"
)

completed_weeks = 13
total_weeks = 13

progress = completed_weeks / total_weeks

st.sidebar.progress(progress)

st.sidebar.metric(
    "Hazırlanan Hafta",
    f"{completed_weeks}/{total_weeks}"
)

st.sidebar.metric(
    "İlerleme",
    f"{progress:.1%}"
)

st.sidebar.success(
    "13 haftalık ders içeriği tamamlandı."
)


# =====================================================
# NEXT PHASE
# =====================================================

st.sidebar.divider()

st.sidebar.subheader(
    "Akademik Araştırma Aşaması"
)

st.sidebar.markdown("""
- ⏳ Literatür taraması
- ⏳ Kontrollü performans deneyleri
- ⏳ Nihai model seçimi
- ⏳ Akademik sonuç raporu
- ⏳ PowerPoint sunumu
- ⏳ Sınav hazırlığı
""")

st.sidebar.caption(
    "Her yöntemin model performansına katkısı "
    "deneysel olarak ölçülecek ve raporlanacaktır."
)


# =====================================================
# DATASET INFORMATION
# =====================================================

st.sidebar.divider()

st.sidebar.subheader(
    "Veri Seti"
)

st.sidebar.write(
    f"Gözlem Sayısı: {df.shape[0]}"
)

st.sidebar.write(
    f"Sütun Sayısı: {df.shape[1]}"
)

st.sidebar.markdown(
    "[Kaggle Titanic Dataset]"
    "(https://www.kaggle.com/c/titanic)"
)


# =====================================================
# PAGE ROUTING
# =====================================================

selected_module = weeks[selected_week]

selected_module.render(df)
