
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from src.week02_statistics import calculate_statistics


# ==========================================
# 1. EKSIK DEGER ANALIZI
# ==========================================

def analyze_missing_values(df):

    missing = pd.DataFrame({
        "Missing Count": df.isna().sum(),
        "Missing Ratio (%)": df.isna().mean() * 100
    })

    return missing.sort_values(
        "Missing Count",
        ascending=False
    )


# ==========================================
# 2. AGE IMPUTATION
# ==========================================

def fill_age(df, method="Median"):

    result = df.copy()

    if method == "Mean":

        value = result["Age"].mean()

        result["Age"] = result["Age"].fillna(value)

    elif method == "Median":

        value = result["Age"].median()

        result["Age"] = result["Age"].fillna(value)

    elif method == "Group Median":

        group_medians = (
            result.groupby("Pclass")["Age"]
            .transform("median")
        )

        result["Age"] = result["Age"].fillna(
            group_medians
        )

        # Bir grubun tum yaslari eksikse
        # genel medyan ile doldur
        result["Age"] = result["Age"].fillna(
            result["Age"].median()
        )

    return result


# ==========================================
# 3. EMBARKED IMPUTATION
# ==========================================

def fill_embarked(df):

    result = df.copy()

    mode = result["Embarked"].mode().iloc[0]

    result["Embarked"] = result["Embarked"].fillna(
        mode
    )

    return result


# ==========================================
# 4. AYKIRI DEGER ANALIZI
# ==========================================

def get_outlier_bounds(series):

    stats = calculate_statistics(series)

    return (
        stats["Lower Bound"],
        stats["Upper Bound"]
    )


def detect_outliers(df, column):

    lower, upper = get_outlier_bounds(
        df[column]
    )

    return df[
        (df[column] < lower) |
        (df[column] > upper)
    ]


def handle_outliers(df, column, method="Keep"):

    result = df.copy()

    lower, upper = get_outlier_bounds(
        result[column]
    )

    if method == "Capping":

        result[column] = result[column].clip(
            lower=lower,
            upper=upper
        )

    elif method == "Remove":

        mask = (
            result[column].between(lower, upper)
            | result[column].isna()
        )

        result = result[mask].copy()

    return result


# ==========================================
# 5. KATEGORIK ENCODING
# ==========================================

def encode_categories(df, drop_first=True):

    result = df.copy()

    # Binary mapping
    result["Sex"] = result["Sex"].map({
        "male": 0,
        "female": 1
    })

    # One-Hot Encoding
    result = pd.get_dummies(
        result,
        columns=["Embarked"],
        drop_first=drop_first,
        dtype=int
    )

    return result


# ==========================================
# 6. ORNEK PREPROCESSING AKISI
# ==========================================

def preprocess_data(
    df,
    age_method="Median",
    outlier_method="Keep",
    cabin_method="Drop",
    drop_first=True
):

    result = df.copy()

    # Tamamen ayni satirlari kaldir
    result = result.drop_duplicates()

    # Eksik yaslari doldur
    result = fill_age(
        result,
        method=age_method
    )

    # Eksik limanlari doldur
    result = fill_embarked(result)

    # Fare aykiri deger yonetimi
    result = handle_outliers(
        result,
        column="Fare",
        method=outlier_method
    )

    # Cabin alternatifleri
    if cabin_method == "Unknown":

        result["Cabin"] = result["Cabin"].fillna(
            "Unknown"
        )

    elif cabin_method == "HasCabin":

        result["HasCabin"] = (
            result["Cabin"].notna().astype(int)
        )

        result = result.drop(columns=["Cabin"])

    elif cabin_method == "Drop":

        result = result.drop(columns=["Cabin"])

    # Kategorik kodlama
    result = encode_categories(
        result,
        drop_first=drop_first
    )

    return result


# ==========================================
# 7. STREAMLIT EKRANI
# ==========================================

def render(df):

    st.title("Hafta 03 - Veri Ön İşleme")
    st.caption('Ders akışındaki yeri: Bu hafta aday ön işleme yöntemlerini öğreniyoruz; başarı katkıları sonraki deneylerde ölçülecek.')

    st.markdown('**Amaç:** Eksik, tekrarlı, aykırı ve kategorik verileri yönetmek.\n\n**Neden gerekli?** Modellerin sayısal ve tutarlı girdilere ihtiyacı vardır; eksik bilgiyi bilinçsizce silmek bilgi kaybettirebilir.\n\n**Titanic uygulaması:** Ham train.csv üzerinde yöntemlerin etkisi kopyalarla gösterilir; model eğitilmez.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('Medyan, mod, One-Hot ve HasCabin aday yöntemlerdir. Fare için Keep, Capping ve Remove seçeneklerini öğreniyoruz; katkıları sonraki deneylerde ölçülecek.')
    st.caption('Medyan, mod, One-Hot ve HasCabin aday yöntemlerdir. Fare için Keep, Capping ve Remove seçeneklerini öğreniyoruz; katkıları sonraki deneylerde ölçülecek.')

    st.write("""
    Eksik değerleri, tekrarlanan kayıtları,
    aykırı değerleri ve kategorik değişkenleri
    analiz ediyoruz.
    """)

    st.info("""
    Bu ekran eğitim amaçlı bir veri ön işleme
    laboratuvarıdır. Ham veri değişmez.
    Model eğitiminde ön işleme parametreleri
    yalnızca eğitim verisinden öğrenilecektir.
    """)

    # Genel metrikler

    c1, c2, c3 = st.columns(3)

    c1.metric("Toplam Gözlem", len(df))

    c2.metric(
        "Eksik Hücre",
        int(df.isna().sum().sum())
    )

    c3.metric(
        "Eksik Sütun",
        int((df.isna().sum() > 0).sum())
    )

    tabs = st.tabs([
        "Eksik Veri Analizi",
        "Imputation",
        "Duplicate",
        "Outlier",
        "Encoding",
        "İşlenmiş Veri",
        "Haftalık Özet"
    ])


    # --------------------------------------
    # TAB 1 - EKSIK VERI ANALIZI
    # --------------------------------------

    with tabs[0]:

        st.header("Missing Values")

        missing = analyze_missing_values(df)

        st.dataframe(missing.round(2))

        missing_only = missing[
            missing["Missing Count"] > 0
        ]

        st.subheader("Eksik Değer Sayıları")

        st.bar_chart(
            missing_only["Missing Count"]
        )

        st.subheader("Missing Value Heatmap")

        fig, ax = plt.subplots(figsize=(12, 5))

        sns.heatmap(
            df.isna(),
            cbar=False,
            yticklabels=False,
            cmap=["#0D9488", "#D97706"],
            ax=ax
        )

        ax.set_title("Eksik Veri Haritası")

        st.pyplot(fig)
        plt.close(fig)

        st.caption("""
        Yeşil: Mevcut değer
        Turuncu: Eksik değer
        """)

        st.latex(
            r"Missing\ Ratio="
            r"\frac{Missing\ Count}{n}\times100"
        )


    # --------------------------------------
    # TAB 2 - IMPUTATION
    # --------------------------------------

    with tabs[1]:

        st.header("Eksik Değer Doldurma")
        st.subheader("Eksik Veri Doldurmada Kullanılacak İstatistikler")
        st.caption("Kaynak: ham train.csv; eksik olmayan Age ve Embarked değerleri. Bu değerler yalnızca ders gösterimidir.")
        st.dataframe(pd.DataFrame([
            {"İstatistik": "Age Mean", "Değer": f"{df['Age'].mean():.2f}", "Amaç": "Eksik yaşları ortalamayla doldurma"},
            {"İstatistik": "Age Median", "Değer": f"{df['Age'].median():.2f}", "Amaç": "Uç değerlerden daha az etkilenen doldurma"},
            {"İstatistik": "Embarked Mode", "Değer": str(df['Embarked'].mode().iloc[0]), "Amaç": "Eksik limanı en sık kategoriyle doldurma"}
        ]), hide_index=True)
        with st.popover("ℹ️ Eğitimde hangi değerler kullanılır?"):
            st.write("Nihai pipeline bu tablodaki değerleri kopyalamaz; her eğitim fold'unda medyan ve modu yeniden öğrenir.")

        age_method = st.radio(
            "Age doldurma yöntemi",
            ["Mean", "Median", "Group Median"],
            index=1,
            horizontal=True
        )

        filled = fill_age(
            df,
            method=age_method
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Eksik Yaş - Önce",
            int(df["Age"].isna().sum())
        )

        c2.metric(
            "Eksik Yaş - Sonra",
            int(filled["Age"].isna().sum())
        )

        c3.metric(
            "Yeni Ortalama",
            f"{filled['Age'].mean():.2f}"
        )

        missing_mask = df["Age"].isna()

        comparison = df.loc[
            missing_mask,
            ["PassengerId", "Pclass", "Age"]
        ].copy()

        comparison["Filled Age"] = filled.loc[
            missing_mask,
            "Age"
        ]

        st.subheader("Doldurulan Yaş Değerleri")

        st.dataframe(comparison)

        if age_method == "Group Median":

            st.subheader("Sınıf Bazlı Medyanlar")

            st.dataframe(
                df.groupby("Pclass")["Age"]
                .median()
                .to_frame("Median Age")
            )

        st.subheader("Doldurma Öncesi ve Sonrası")

        fig, ax = plt.subplots(figsize=(10, 4))

        sns.histplot(
            df["Age"].dropna(),
            bins=20,
            binrange=(0, 80),
            stat="density",
            color="blue",
            alpha=0.4,
            label="Önce",
            ax=ax
        )

        sns.histplot(
            filled["Age"],
            bins=20,
            binrange=(0, 80),
            stat="density",
            color="orange",
            alpha=0.4,
            label="Sonra",
            ax=ax
        )

        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

        # Embarked Mode

        st.subheader("Embarked - Mode Imputation")

        embarked_mode = df["Embarked"].mode().iloc[0]

        st.write("Mode:", embarked_mode)

        st.write(
            "Eksik değer:",
            int(df["Embarked"].isna().sum())
        )

        st.bar_chart(
            df["Embarked"].value_counts()
        )

        # Cabin alternatifleri

        st.subheader("Cabin Sütunu — Eksiklikten Özellik Üretme")
        st.write("Kabin numarası bilinmese bile kabin bilgisinin mevcut olması yararlı bir gösterge olabilir. HasCabin gerçek kabin sahipliğini değil, kaydın mevcut olmasını temsil eder.")
        with st.popover("ℹ️ Neden HasCabin?"):
            st.write("Drop: sütunu kaldırır. Unknown: eksikleri ayrı kategori yapar. HasCabin: kayıt varsa 1, yoksa 0 üretir. HasCabin, eksik kabin bilgisinden yeni bir özellik üretir. Faydasını sonraki kontrollü model deneylerinde ölçeceğiz.")

        cabin_method = st.radio(
            "Cabin yönetim yöntemi",
            ["Drop", "Unknown", "HasCabin"],
            index=2,
            help="HasCabin öğretim amaçlı başlangıç seçeneğidir; diğer yöntemlerle karşılaştırılacaktır."
        )

        st.write(
            "Eksik Cabin oranı:",
            f"%{df['Cabin'].isna().mean() * 100:.2f}"
        )

        if cabin_method == "HasCabin":

            cabin_preview = df[["Cabin"]].copy()

            cabin_preview["HasCabin"] = (
                cabin_preview["Cabin"]
                .notna()
                .astype(int)
            )

            st.dataframe(cabin_preview.head(15))

        elif cabin_method == "Unknown":

            st.dataframe(
                df["Cabin"]
                .fillna("Unknown")
                .head(15)
            )

        else:

            st.info(
                "Cabin işlenmiş kopyadan çıkarılacak."
            )


    # --------------------------------------
    # TAB 3 - DUPLICATE
    # --------------------------------------

    with tabs[2]:

        st.header("Tekrarlanan Kayıtlar")

        duplicate_count = df.duplicated().sum()

        duplicate_id = (
            df["PassengerId"].duplicated().sum()
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Tam Satır Tekrarı",
            int(duplicate_count)
        )

        c2.metric(
            "PassengerId Tekrarı",
            int(duplicate_id)
        )

        st.dataframe(
            df[df.duplicated(keep=False)]
        )

        st.subheader("Tekrar Eden Yolcu Kimlikleri")

        st.dataframe(
            df[
                df["PassengerId"].duplicated(
                    keep=False
                )
            ]
        )

        st.info("""
        Aynı yaşa ve ücrete sahip iki yolcu,
        aynı kişi olmak zorunda değildir.
        """)


    # --------------------------------------
    # TAB 4 - OUTLIER
    # --------------------------------------

    with tabs[3]:

        st.header("Fare - Aykırı Değer Yönetimi")

        lower, upper = get_outlier_bounds(
            df["Fare"]
        )

        outliers = detect_outliers(
            df,
            "Fare"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Alt Sınır", f"{lower:.2f}")

        c2.metric("Üst Sınır", f"{upper:.2f}")

        c3.metric("Aykırı Gözlem", len(outliers))

        outlier_method = st.radio(
            "Aykırı değer yönetimi",
            ["Keep", "Capping", "Remove"],
            horizontal=True
        )

        handled = handle_outliers(
            df,
            "Fare",
            method=outlier_method
        )

        st.subheader("Önce ve Sonra - Box Plot")

        comparison = pd.concat([
            df["Fare"].rename("Önce"),
            handled["Fare"].rename("Sonra")
        ], axis=1)

        fig, ax = plt.subplots(figsize=(10, 4))

        sns.boxplot(
            data=comparison,
            orient="h",
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("İstatistiksel Karşılaştırma")

        stats_comparison = pd.DataFrame({
            "Önce": df["Fare"].describe(),
            "Sonra": handled["Fare"].describe()
        })

        st.dataframe(stats_comparison.round(3))

        st.metric(
            "Silinen Gözlem",
            len(df) - len(handled)
        )

        st.subheader("Potansiyel Aykırı Değerler")

        st.dataframe(
            outliers[
                ["PassengerId", "Pclass", "Fare"]
            ]
        )

        st.warning("""
        IQR sınırlarının dışındaki değerler
        mutlaka hatalı değildir.
        """)


    # --------------------------------------
    # TAB 5 - ENCODING
    # --------------------------------------

    with tabs[4]:

        st.header("Categorical Encoding")

        st.subheader("Binary Mapping - Sex")

        sex_preview = df[["Sex"]].head(10).copy()

        sex_preview["Sex_Encoded"] = (
            sex_preview["Sex"].map({
                "male": 0,
                "female": 1
            })
        )

        st.dataframe(sex_preview)

        st.subheader("One-Hot Encoding - Embarked")

        drop_first = st.checkbox(
            "İlk kategoriyi çıkar (drop_first)",
            value=True
        )

        embarked_preview = fill_embarked(
            df
        )[["Embarked"]].head(15)

        encoded_preview = pd.get_dummies(
            embarked_preview,
            columns=["Embarked"],
            drop_first=drop_first,
            dtype=int
        )

        st.write("Önce")

        st.dataframe(embarked_preview)

        st.write("Sonra")

        st.dataframe(encoded_preview)

        st.subheader("Ordinal Değişken - Pclass")

        st.dataframe(pd.DataFrame({
            "Pclass": [1, 2, 3],
            "Anlamı": [
                "Birinci sınıf",
                "İkinci sınıf",
                "Üçüncü sınıf"
            ]
        }))


    # --------------------------------------
    # TAB 6 - ISLENMIS VERI
    # --------------------------------------

    with tabs[5]:

        st.header("Veri Ön İşleme Sonucu")

        processed = preprocess_data(
            df,
            age_method=age_method,
            outlier_method=outlier_method,
            cabin_method=cabin_method,
            drop_first=drop_first
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Gözlem Sayısı",
            len(processed),
            delta=len(processed) - len(df)
        )

        c2.metric(
            "Sütun Sayısı",
            processed.shape[1],
            delta=processed.shape[1] - df.shape[1]
        )

        c3.metric(
            "Eksik Hücre",
            int(processed.isna().sum().sum())
        )

        st.subheader("Ham Veri")

        st.dataframe(df.head(10))

        st.subheader("İşlenmiş Veri")

        st.dataframe(processed.head(10))

        st.subheader("Eksik Değer Karşılaştırması")

        missing_comparison = pd.DataFrame({
            "Önce": df.isna().sum(),
            "Sonra": processed.isna().sum()
        })

        st.dataframe(missing_comparison)

        st.subheader("Uygulanan Yöntemler")

        st.write("Age:", age_method)
        st.write("Embarked: Mode")
        st.write("Cabin:", cabin_method)
        st.write("Fare:", outlier_method)
        st.write("Sex: Binary Mapping")
        st.write("Embarked: One-Hot Encoding")

        st.download_button(
            label="İşlenmiş Veriyi CSV İndir",
            data=processed.to_csv(index=False),
            file_name="titanic_week03_processed.csv",
            mime="text/csv"
        )

        st.warning("""
        Bu CSV eğitim amaçlıdır.
        Name ve Ticket gibi metinsel sütunlar
        henüz model eğitimine uygun hale
        getirilmemiştir.

        Model eğitiminde bu CSV'yi doğrudan
        kullanmayacağız.
        """)


    # --------------------------------------
    # TAB 7 - HAFTALIK OZET
    # --------------------------------------

    with tabs[6]:

        st.header("Haftalık Özet")

        summary = pd.DataFrame({
            "Yöntem": [
                "Missing Value Analysis",
                "Mean Imputation",
                "Median Imputation",
                "Group Median",
                "Mode Imputation",
                "Duplicate Analysis",
                "IQR",
                "Capping",
                "Binary Mapping",
                "One-Hot Encoding",
                "Ordinal Encoding"
            ],
            "Kullanım Amacı": [
                "Eksik değerleri belirlemek",
                "Ortalama ile doldurmak",
                "Medyan ile doldurmak",
                "Gruba göre doldurmak",
                "Kategorik eksikleri doldurmak",
                "Tekrarlanan kayıtları bulmak",
                "Aykırı değerleri tespit etmek",
                "Aykırı değerleri sınırlandırmak",
                "İki kategoriyi sayısallaştırmak",
                "Nominal kategorileri kodlamak",
                "Sıralı kategorileri temsil etmek"
            ]
        })

        st.dataframe(summary, hide_index=True)

        st.success("""
        Veri ön işleme yöntemlerini öğrendik
        ve Titanic üzerinde uyguladık.

        Sonraki hafta veri dönüşümleri:
        Min-Max, StandardScaler, RobustScaler
        ve Log Transform.
        """)
