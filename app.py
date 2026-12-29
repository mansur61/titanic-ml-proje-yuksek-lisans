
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
        "Titanic yolcularının hayatta kalma durumunu tahmin etmek için önce yolcu "
        "kayıtlarını inceledik. Ardından şu soruyu sınadık: Aynı yolcular için daha iyi "
        "tahmin elde etmemizi hangi seçim sağlıyor — veriyi hazırlama biçimi mi, "
        "modele verdiğimiz bilgiler mi, yoksa kullandığımız sınıflandırıcı mı?"
    )
    st.subheader("Projede haftadan haftaya nasıl ilerledik?")
    st.markdown("""
| Hafta | Titanic projesinde ne yaptık? |
|---|---|
| 1 · Veriyi tanıma | Her satırı bir yolcu, sağkalım durumunu tahmin hedefi olarak ele aldık. |
| 2 · İstatistik | Yaş ve bilet ücretinin dağılımlarını özetledik, sıra dışı değerleri inceledik. |
| 3 · Ön işleme | Yaşı eksik yolcuları korumak için ortalama, medyan ve bilet sınıfına göre medyanla tamamlamayı karşılaştırdık. |
| 4 · Dönüşümler | Yüksek ücretlerin etkisini incelemek için özgün ücret ile logaritmik ücreti karşılaştırdık. |
| 5 · Keşifsel analiz | Sağkalım oranlarını cinsiyete ve bilet sınıfına göre grafiklerle inceledik. |
| 6 · İlişkiler | Sayısal değişkenler arasındaki korelasyonu ve kategorik değişkenlerin sağkalımla ilişkisini inceledik. |
| 7 · Özellik üretimi | Aile büyüklüğü, yalnız seyahat, unvan ve kabin kaydı özelliklerini türettik. |
| 8 · Eğitim düzeni | Sağkalım oranını koruyarak 712 yolcuyu geliştirme, 179 yolcuyu test için ayırdık. |
| 9 · Optimizasyon | Öğrenme hızının gradyan inişinde kaybın azalmasını nasıl etkilediğini izledik. |
| 10 · Model eğitimi | Lojistik regresyonu başlangıç modeli olarak alıp komşuluk, ağaç ve destek vektör yöntemlerini denedik. |
| 11 · Değerlendirme | Doğrulukla birlikte F1, duyarlılık ve karışıklık matrisini inceleyerek hangi yolcuları kaçırdığımızı belirledik. |
| 12 · Hipotez testleri | Sağkalım oranlarında gözlenen grup farklarını ve kategorik değişkenler arasındaki ilişkileri sınadık. |
| 13 · Model seçimi ve tahmin | Hiperparametreleri doğrulama sonuçlarına göre seçtik ve eğitilen modellerle yeni yolcular için tahmin ürettik. |
""")
    st.subheader("Akademik performans deneylerinde neyi karşılaştırdık?")
    st.markdown(
        "**Aynı model, farklı yolcu bilgileri.** Lojistik regresyonu ve beş doğrulama "
        "katını sabit tuttuk. Dört yolcu özelliğini birlikte eklediğimizde ortalama F1 "
        "%73,01’den %77,32’ye çıktı. Yalnızca ücrete logaritmik dönüşüm uyguladığımızda "
        "ise F1 %71,74 oldu."
    )
    st.markdown(
        "**Aynı veri, farklı modeller.** Lojistik regresyon, K en yakın komşu, destek "
        "vektör makinesi, karar ağacı ve rastgele ormanın ayarlarını geliştirme kümesinde "
        "karşılaştırdık. Seçilen rastgele orman, ayrılan 179 test yolcusunda %74,63 F1 "
        "elde etti. Başlangıç modelinde bu değer %72,44’tü. Rastgele orman sağ kalan "
        "dört yolcuyu daha belirledi, ancak üç ek yanlış sağkalım tahmini yaptı."
    )
    st.caption("Sol menüdeki Akademik Performans Deneyleri bölümünde karşılaştırmaları "
               "inceleyebilir, Harici Test bölümünde modellerin etiketsiz yolcular için "
               "ürettiği tahminleri görebilirsiniz.")
else:
    weeks[selected].render(df)
