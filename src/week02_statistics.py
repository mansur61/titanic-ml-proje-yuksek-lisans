
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. İSTATİSTİKSEL HESAPLAMALAR
# ==========================================

def calculate_statistics(series):

    # Eksik değerleri hesaplama dışında bırak
    data = series.dropna()

    mean = data.mean()
    median = data.median()
    mode = data.mode().tolist()

    variance = data.var(ddof=1)
    std = data.std(ddof=1)

    minimum = data.min()
    maximum = data.max()
    range_value = maximum - minimum

    q1 = data.quantile(0.25)
    q2 = data.quantile(0.50)
    q3 = data.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    cv = (std / mean) * 100 if mean != 0 else np.nan

    return {
        "Count": data.count(),
        "Missing": series.isna().sum(),
        "Mean": mean,
        "Median": median,
        "Mode": mode,
        "Variance": variance,
        "Std": std,
        "Min": minimum,
        "Max": maximum,
        "Range": range_value,
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "IQR": iqr,
        "Lower Bound": lower_bound,
        "Upper Bound": upper_bound,
        "CV": cv
    }


# ==========================================
# 2. AYKIRI DEĞER TESPİTİ
# ==========================================

def detect_outliers(df, column):

    stats = calculate_statistics(df[column])

    lower = stats["Lower Bound"]
    upper = stats["Upper Bound"]

    return df[
        (df[column] < lower) |
        (df[column] > upper)
    ]


# ==========================================
# 3. VARYANS HESAPLAMA ADIMLARI
# ==========================================

def calculate_variance_steps(series):

    data = series.dropna()
    mean = data.mean()

    table = pd.DataFrame({
        "Xi": data,
        "Ortalama": mean,
        "Xi - Ortalama": data - mean,
        "Farkın Karesi": (data - mean) ** 2
    })

    return table


# ==========================================
# 4. STREAMLIT EKRANI
# ==========================================

def render(df):

    st.title("Hafta 02 - Tanımlayıcı İstatistik")
    st.caption('Ders akışındaki yeri: Bu istatistikler sonraki veri hazırlama yöntemlerini anlamaya temel oluşturur.')

    st.markdown('**Amaç:** Merkezi eğilim, yayılım ve konum ölçülerini öğrenmek.\n\n**Neden gerekli?** Eksik veri doldurma, aykırı değer tespiti ve ölçekleme için dağılımı anlamak gerekir.\n\n**Titanic uygulaması:** Seçilen sütunun eksik olmayan değerleri üzerinden istatistik hesaplanır; ham train.csv kullanılır.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('Medyan ve IQR sonraki haftalara temel sağlar; burada hesaplanan değerler nihai pipeline içine doğrudan aktarılmaz.')
    st.caption('Medyan ve IQR sonraki haftalara temel sağlar; burada hesaplanan değerler nihai pipeline içine doğrudan aktarılmaz.')

    st.write("""
    Merkezi eğilim, yayılım ve konum
    ölçülerini Titanic verisi üzerinde
    hesaplıyoruz.
    """)

    column = st.selectbox(
        "İncelenecek değişken",
        ["Age", "Fare", "SibSp", "Parch"]
    )

    data = df[column].dropna()

    if data.empty:
        st.warning("Geçerli gözlem bulunamadı.")
        return

    stats = calculate_statistics(df[column])

    tabs = st.tabs([
        "Genel İstatistikler",
        "Merkezi Eğilim",
        "Yayılım",
        "Çeyreklikler ve IQR",
        "Elle Hesaplama",
        "Haftalık Özet"
    ])

    # --------------------------------------
    # TAB 1 - GENEL İSTATİSTİKLER
    # --------------------------------------

    with tabs[0]:

        st.header("Veri Setinin Özeti")

        c1, c2, c3 = st.columns(3)

        c1.metric("Geçerli Gözlem", stats["Count"])
        c2.metric("Eksik Gözlem", stats["Missing"])
        c3.metric("Ortalama", f"{stats['Mean']:.2f}")

        st.subheader("Pandas Describe")

        st.dataframe(
            data.describe().to_frame("Değer")
        )

        st.subheader("Seçilen Sütunun Tanımlayıcı İstatistikleri")
        st.caption(f"Kaynak: ham train.csv, {column} sütunu; {len(data)} geçerli değer. Eksikler hesaplamaya katılmaz. Varyans ve standart sapma örneklem (n-1) ile hesaplanır.")
        with st.popover("ℹ️ Bu değerler neden hesaplanıyor?"):
            st.write("Mean ve Median: merkez ve eksik doldurma adayları; Mode: en sık değer; Std ve Variance: yayılım; Q1, Q3 ve IQR: aykırı değer sınırları; CV: ortalamaya göre göreli yayılım (oran ölçeğinde anlamlı).")

        summary = pd.DataFrame([
            {
                "İstatistik": key,
                "Ne anlatır?": {"Count":"Geçerli değer sayısı","Missing":"Eksik değer sayısı","Mean":"Aritmetik ortalama","Median":"Ortanca","Mode":"En sık değerler","Variance":"Örneklem varyansı","Std":"Örneklem standart sapması","Min":"En küçük değer","Max":"En büyük değer","Range":"Maksimum - minimum","Q1":"%25 çeyrekliği","Q2":"%50 çeyrekliği","Q3":"%75 çeyrekliği","IQR":"Q3 - Q1","Lower Bound":"Q1 - 1.5 IQR","Upper Bound":"Q3 + 1.5 IQR","CV":"Standart sapma / ortalama (%)"}.get(key, ""),
                "Değer": (
                    str(value)
                    if isinstance(value, list)
                    else f"{value:.4f}"
                )
            }
            for key, value in stats.items()
        ])

        st.dataframe(summary, hide_index=True)

    # --------------------------------------
    # TAB 2 - MERKEZİ EĞİLİM
    # --------------------------------------

    with tabs[1]:

        st.header("Mean, Median, Mode")

        c1, c2, c3 = st.columns(3)

        c1.metric("Mean", f"{stats['Mean']:.2f}")
        c2.metric("Median", f"{stats['Median']:.2f}")

        c3.metric(
            "Mode",
            ", ".join(map(str, stats["Mode"]))
        )

        st.latex(
            r"\bar{x}=\frac{\sum_{i=1}^{n}x_i}{n}"
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        if column in ["Age", "Fare"]:
            sns.histplot(
                data,
                bins=20,
                kde=True,
                ax=ax
            )
        else:
            sns.countplot(x=data, ax=ax)

        ax.axvline(
            stats["Mean"],
            color="red",
            linestyle="--",
            label="Mean"
        )

        ax.axvline(
            stats["Median"],
            color="green",
            linestyle="--",
            label="Median"
        )

        # Countplot eksenindeki kategori konumları
        # doğrudan sayısal değer olmayabilir.
        if column in ["SibSp", "Parch"]:
            ax.clear()
            counts = data.value_counts().sort_index()

            ax.bar(counts.index, counts.values)

            ax.axvline(
                stats["Mean"],
                color="red",
                linestyle="--",
                label="Mean"
            )

            ax.axvline(
                stats["Median"],
                color="green",
                linestyle="--",
                label="Median"
            )

        ax.set_title(f"{column} Dağılımı")
        ax.set_xlabel(column)
        ax.set_ylabel("Frekans")
        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

        st.info("""
        Mean uç değerlerden etkilenebilir.
        Median uç değerlere karşı daha dayanıklıdır.
        Mode en sık görülen değerdir.
        """)

        st.subheader("Kategorik Değişkenlerde Mode")

        port_counts = df["Embarked"].value_counts()

        st.bar_chart(port_counts)

        st.write(
            "En sık görülen liman:",
            df["Embarked"].mode().tolist()
        )

    # --------------------------------------
    # TAB 3 - YAYILIM
    # --------------------------------------

    with tabs[2]:

        st.header("Variance ve Standard Deviation")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Variance",
            f"{stats['Variance']:.2f}"
        )

        c2.metric(
            "Std. Deviation",
            f"{stats['Std']:.2f}"
        )

        c3.metric(
            "Range",
            f"{stats['Range']:.2f}"
        )

        st.latex(
            r"s^2=\frac{\sum_{i=1}^{n}"
            r"(x_i-\bar{x})^2}{n-1}"
        )

        st.latex(r"s=\sqrt{s^2}")

        st.subheader("Örneklem ve Popülasyon")

        comparison = pd.DataFrame({
            "Yöntem": [
                "Örneklem (ddof=1)",
                "Popülasyon (ddof=0)"
            ],
            "Varyans": [
                data.var(ddof=1),
                data.var(ddof=0)
            ],
            "Standart Sapma": [
                data.std(ddof=1),
                data.std(ddof=0)
            ]
        })

        st.dataframe(comparison, hide_index=True)

        st.subheader("Coefficient of Variation")

        st.latex(r"CV=\frac{s}{\bar{x}}\times100")

        st.metric(
            "CV",
            f"%{stats['CV']:.2f}"
        )

    # --------------------------------------
    # TAB 4 - ÇEYREKLİKLER VE IQR
    # --------------------------------------

    with tabs[3]:

        st.header("Quartile ve IQR")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Q1", f"{stats['Q1']:.2f}")
        c2.metric("Q2", f"{stats['Q2']:.2f}")
        c3.metric("Q3", f"{stats['Q3']:.2f}")
        c4.metric("IQR", f"{stats['IQR']:.2f}")

        st.latex(r"IQR=Q_3-Q_1")

        st.latex(r"Lower=Q_1-1.5\times IQR")
        st.latex(r"Upper=Q_3+1.5\times IQR")

        c1, c2 = st.columns(2)

        c1.metric(
            "Alt Sınır",
            f"{stats['Lower Bound']:.2f}"
        )

        c2.metric(
            "Üst Sınır",
            f"{stats['Upper Bound']:.2f}"
        )

        fig, ax = plt.subplots(figsize=(9, 3))

        sns.boxplot(x=data, ax=ax)

        ax.axvline(
            stats["Lower Bound"],
            color="red",
            linestyle="--",
            label="Alt Sınır"
        )

        ax.axvline(
            stats["Upper Bound"],
            color="orange",
            linestyle="--",
            label="Üst Sınır"
        )

        ax.legend()
        ax.set_title(f"{column} - Box Plot")

        st.pyplot(fig)
        plt.close(fig)

        outliers = detect_outliers(df, column)

        st.metric(
            "Aykırı Gözlem Sayısı",
            len(outliers)
        )

        st.write(
            "Aykırı gözlem oranı:",
            f"%{len(outliers) / len(data) * 100:.2f}"
        )

        st.dataframe(
            outliers[
                ["PassengerId", "Name", column]
            ]
        )

        st.warning("""
        Bu hafta aykırı değerleri yalnızca
        tespit ediyoruz. Henüz silme veya
        değiştirme işlemi yapmıyoruz.
        """)

    # --------------------------------------
    # TAB 5 - ELLE HESAPLAMA
    # --------------------------------------

    with tabs[4]:

        st.header("Adım Adım Varyans Hesaplama")

        sample = data.head(5)

        st.write("Başlangıç verisi:", sample.tolist())

        values = []

        for i, value in enumerate(sample):

            new_value = st.number_input(
                f"X{i + 1}",
                value=float(value),
                key=f"week02_{column}_{i}"
            )

            values.append(new_value)

        sample = pd.Series(values)

        sample_stats = calculate_statistics(sample)

        st.write(
            "Sıralanmış veri:",
            sorted(values)
        )

        steps = calculate_variance_steps(sample)

        st.dataframe(steps.round(4))

        squared_sum = steps["Farkın Karesi"].sum()

        n = len(sample)

        st.write("Gözlem sayısı:", n)
        st.write("Ortalama:", sample.mean())
        st.write("Kareler toplamı:", squared_sum)

        if n > 1:

            st.latex(
                rf"s^2=\frac{{{squared_sum:.4f}}}"
                rf"{{{n}-1}}"
                rf"={sample_stats['Variance']:.4f}"
            )

            st.latex(
                rf"s=\sqrt{{{sample_stats['Variance']:.4f}}}"
                rf"={sample_stats['Std']:.4f}"
            )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Mean",
            f"{sample_stats['Mean']:.2f}"
        )

        c2.metric(
            "Median",
            f"{sample_stats['Median']:.2f}"
        )

        c3.metric(
            "IQR",
            f"{sample_stats['IQR']:.2f}"
        )

        fig, ax = plt.subplots(figsize=(8, 3))

        sns.boxplot(x=sample, ax=ax)

        st.pyplot(fig)
        plt.close(fig)

        st.caption("""
        Buradaki değişiklikler sadece matematiksel
        deney içindir. Orijinal veri seti değişmez.
        """)

    # --------------------------------------
    # TAB 6 - HAFTALIK ÖZET
    # --------------------------------------

    with tabs[5]:

        st.header("Bu Hafta Neler Öğrendik?")

        summary = pd.DataFrame({
            "Yöntem": [
                "Mean",
                "Median",
                "Mode",
                "Variance",
                "Standard Deviation",
                "Range",
                "Quartile",
                "IQR",
                "Percentile",
                "CV"
            ],
            "Kullanım Amacı": [
                "Ortalama değer",
                "Dayanıklı merkezi değer",
                "En sık görülen değer",
                "Ortalamadan karesel yayılım",
                "Orijinal birimde yayılım",
                "Min ve max arasındaki fark",
                "Verinin konum ölçüleri",
                "Merkezi %50'nin yayılımı",
                "Yüzdelik konum",
                "Göreceli değişkenlik"
            ]
        })

        st.dataframe(summary, hide_index=True)

        st.info("""
        Bu hafta veri setini istatistiksel
        olarak analiz ettik.

        Eksik değer doldurmadık.
        Aykırı değer silmedik.
        Normalizasyon yapmadık.
        Model eğitmedik.
        """)
