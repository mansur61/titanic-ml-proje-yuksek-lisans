
from pathlib import Path
from urllib.parse import quote
import streamlit as st


ROOT = Path(__file__).resolve().parent.parent


# ==========================================
# AKADEMİK LİTERATÜR KAYNAKLARI
# ==========================================

REFERENCES = [
    (
        "Varma & Simon (2006)",
        "Bias in error estimation when using cross-validation for model selection",
        "https://doi.org/10.1186/1471-2105-7-91",
        "Model seçimi için kullanılan CV skorunun iyimser "
        "olabileceğini gösterir. Biz bağımsız test ayırdık; "
        "Nested Cross Validation uygulamadık.",
        "CV used for selection may yield optimistic estimates. "
        "We reserved a holdout but did not use nested CV."
    ),
    (
        "Jolliffe & Cadima (2016)",
        "Principal component analysis: a review and recent developments",
        "https://doi.org/10.1098/rsta.2015.0202",
        "PCA varyansı korur, hedef değişkeni doğrudan kullanmaz. "
        "%95 varyans deneyinde F1 %72,97; baseline %73,01. "
        "Nihai modelde kullanılmadı.",
        "PCA preserves variance rather than directly using the target. "
        "At 95% retained variance, F1 was 72.97% versus 73.01% baseline."
    ),
    (
        "Breiman (2001)",
        "Random Forests",
        "https://doi.org/10.1023/A:1010933404324",
        "Rastgele ağaç toplulukları genelleme sağlayabilir. "
        "Optimize edilmiş Random Forest, CV F1 %77,55 ile "
        "en yüksek gözlenen skoru aldı.",
        "Randomized tree ensembles can improve generalization. "
        "Tuned RF achieved the highest observed CV F1, 77.55%."
    ),
    (
        "Bergstra & Bengio (2012)",
        "Random Search for Hyper-Parameter Optimization",
        "https://jmlr.org/papers/v13/bergstra12a.html",
        "Random Search geniş parametre uzaylarında verimli olabilir. "
        "Sınırlı arama bütçemizde Random Forest GridSearchCV "
        "%77,55, RandomizedSearchCV %75,80 F1 verdi.",
        "Random search can be efficient in large spaces. "
        "In our limited search, RF grid and random F1 were "
        "77.55% and 75.80%."
    ),
    (
        "Chawla et al. (2002)",
        "SMOTE: Synthetic Minority Over-Sampling Technique",
        "https://doi.org/10.1613/jair.953",
        "Sentetik azınlık sınıfı örnekleri üretir. "
        "SMOTE ve SMOTENC deneyleri baseline Logistic Regression "
        "F1 değerini artırmadı. Nihai modelde kullanılmadı.",
        "Synthetic minority sampling did not improve baseline "
        "LR F1 in our SMOTE and SMOTENC experiments."
    ),
    (
        "McNemar (1947)",
        "Note on the sampling error of the difference between "
        "correlated proportions or percentages",
        "https://doi.org/10.1007/BF02295996",
        "Eşleştirilmiş hata oranlarını karşılaştırdık. "
        "p=1,000 elde edildi. H0 reddedilemedi. "
        "F1 farkı doğrudan test edilmedi.",
        "Paired error rates were compared; p=1.000. "
        "The F1 difference was not directly tested."
    ),
    (
        "Guyon et al. (2002)",
        "Gene Selection for Cancer Classification Using "
        "Support Vector Machines",
        "https://doi.org/10.1023/A:1012487302797",
        "RFE ile özellikleri yinelemeli olarak eledik. "
        "Beş özellikli deney F1 %70,60 verdi. "
        "Performans artışı olmadığı için nihai modelde kullanılmadı.",
        "Recursive elimination to five features yielded "
        "70.60% F1 and was not retained."
    ),
    (
        "Bottou (2010)",
        "Large-Scale Machine Learning with Stochastic Gradient Descent",
        "https://leon.bottou.org/publications/pdf/compstat-2010.pdf",
        "SGD güncelleme maliyetini azaltabilir. "
        "Deneyimizde Mini-Batch GD, SGD'den daha kısa sürdü. "
        "Ancak ağırlık güncelleme sayıları eşit değildi.",
        "SGD can reduce per-update cost. Mini-batch was faster "
        "in our experiment, but update counts were unequal."
    ),
    (
        "Tibshirani (1996)",
        "Regression Shrinkage and Selection via the Lasso",
        "https://doi.org/10.1111/j.2517-6161.1996.tb02080.x",
        "L1 Regularization bazı katsayıları sıfırlayabilir. "
        "Logistic Regression deneyinde L1 %72,61, "
        "L2 %73,01 F1 verdi.",
        "L1 can induce sparse coefficients. LR F1 was "
        "72.61% with L1 and 73.01% with L2."
    ),
]


# ==========================================
# İNDİRİLEBİLİR DOSYALAR
# ==========================================

GROUPS = {

    "Akademik Araştırmalar (PDF)": [
        (
            "Türkçe akademik araştırma",
            "docs/academic/Titanic_Akademik_TR.pdf"
        ),
        (
            "İngilizce akademik araştırma",
            "docs/academic/Titanic_Research_EN.pdf"
        ),
    ],

    "Düzenlenebilir Word Makaleleri": [
        (
            "Türkçe akademik makale",
            "docs/academic/Titanic_Makale_TR.docx"
        ),
        (
            "İngilizce akademik makale",
            "docs/academic/Titanic_Paper_EN.docx"
        ),
    ],

    "PowerPoint Sunumları": [
        (
            "13 haftalık ortak ders ve proje sunumu",
            "presentation/Titanic_13_Hafta.pptx"
        ),
        (
            "Temel kavramlar ve yöntem seçimleri rehberi",
            "presentation/Titanic_Kavram_Rehberi.pptx"
        ),
    ],
}


# ==========================================
# DOSYA TÜRLERİ
# ==========================================

MIME = {
    ".pdf": "application/pdf",

    ".docx":
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document",

    ".pptx":
        "application/vnd.openxmlformats-officedocument."
        "presentationml.presentation",
}


# ==========================================
# SAYFANIN OLUŞTURULMASI
# ==========================================

def render(df=None):

    st.title("Makale ve Sunumlar")

    documents, literature = st.tabs([
        "Dosyalar",
        "Literatür Taraması"
    ])


    # ======================================
    # SEKME 1: DOSYALAR
    # ======================================

    with documents:

        for group, files in GROUPS.items():

            st.subheader(group)

            for title, relative in files:

                path = ROOT / relative

                left, right = st.columns([3, 1])

                left.markdown(f"**{title}**")
                left.caption(path.name)

                if path.is_file():

                    right.download_button(
                        label=f"{path.suffix[1:].upper()} indir",
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime=MIME[path.suffix],
                        key=relative
                    )

                else:

                    right.warning("Dosya bulunamadı")

                    left.caption(
                        f"Beklenen konum: {relative}"
                    )

            st.divider()


    # ======================================
    # SEKME 2: LİTERATÜR TARAMASI
    # ======================================

    with literature:

        st.subheader("Akademik Literatür Taraması")

        st.caption(
            "Titanic projesinde kullanılan yöntemleri "
            "destekleyen akademik kaynaklar. "
            "Bu çalışma sistematik literatür taraması değildir."
        )

        language = st.radio(
            "Literatür dili",
            ["Türkçe", "English"],
            horizontal=True
        )

        st.metric(
            "Akademik kaynak sayısı",
            len(REFERENCES)
        )

        for index, reference in enumerate(REFERENCES, start=1):

            author, title, url, tr, en = reference

            with st.expander(
                f"{index}. {author} — {title}"
            ):

                st.markdown(f"**{title}**")

                if language == "Türkçe":

                    st.markdown(
                        "**Araştırma bulgusu ve projemizle ilişkisi**"
                    )

                    st.write(tr)

                else:

                    st.markdown(
                        "**Research findings and project relevance**"
                    )

                    st.write(en)

                scholar_url = (
                    "https://scholar.google.com/scholar?q="
                    + quote(title)
                )

                st.markdown(
                    f"[Akademik yayın / Academic paper]({url})"
                )

                st.markdown(
                    f"[Google Scholar]({scholar_url})"
                )
