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


st.set_page_config(
    page_title="Titanic Data Science Lab",
    page_icon="🚢",
    layout="wide"
)


weeks = [
    "01 - Veriyi Tanıma",
    "02 - Tanımlayıcı İstatistik",
    "03 - Veri Ön İşleme",
    "04 - Veri Dönüşümleri",
    "05 - EDA ve Görselleştirme",
    "06 - Korelasyon Analizi",
    "07 - Feature Engineering ve PCA",
    "08 - Eğitim Hazırlığı",
    "09 - Gradient Descent",
    "10 - Model Eğitimi",
    "11 - Model Değerlendirme",
    "12 - Hipotez Testleri",
    "13 - Proje Sonuçları ve Akademik Araştırma"
]


st.sidebar.title(
    "Titanic Data Science Lab"
)

selected_week = st.sidebar.radio(
    "Ders Programı",
    weeks
)

st.sidebar.divider()

st.sidebar.progress(9 / 13)

st.sidebar.caption(
    "Hazırlanan ders: 9 / 13"
)


df = load_data()


if selected_week == weeks[0]:

    week01_data_understanding.render(df)

elif selected_week == weeks[1]:

    week02_statistics.render(df)

elif selected_week == weeks[2]:

    week03_preprocessing.render(df)

elif selected_week == weeks[3]:

    week04_transformations.render(df)

elif selected_week == weeks[4]:

    week05_eda.render(df)

elif selected_week == weeks[5]:

    week06_correlation.render(df)

elif selected_week == weeks[6]:

    week07_features_pca.render(df)

elif selected_week == weeks[7]:

    week08_training_preparation.render(df)

elif selected_week == weeks[8]:

    week09_gradient_descent.render(df)

else:

    st.title(selected_week)

    st.info(
        "Bu haftayı henüz işlemedik."
    )