
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from collections import defaultdict
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import MinMaxScaler
from pandas.plotting import parallel_coordinates

from src.week04_transformations import split_data


NUMERIC_COLUMNS = [
    "Age",
    "Fare",
    "SibSp",
    "Parch"
]

CATEGORICAL_COLUMNS = [
    "Sex",
    "Pclass",
    "Embarked",
    "Survived"
]


# ==========================================
# 1. SAYISAL ISTATISTIKLER
# ==========================================

def calculate_eda_statistics(series):

    x = series.dropna()

    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)

    return {
        "Count": x.count(),
        "Missing": series.isna().sum(),
        "Mean": x.mean(),
        "Median": x.median(),
        "Variance": x.var(ddof=1),
        "Std": x.std(ddof=1),
        "Min": x.min(),
        "Q1": q1,
        "Q3": q3,
        "Max": x.max(),
        "IQR": q3 - q1,
        "Skewness": x.skew(),
        "Kurtosis": x.kurt()
    }


# ==========================================
# 2. HISTOGRAM BIN HESAPLAMA
# ==========================================

def calculate_bins(series):

    x = series.dropna()

    n = len(x)

    if n == 0:
        return 1, 0, 1

    sturges = int(
        np.ceil(1 + np.log2(n))
    )

    iqr = (
        x.quantile(0.75)
        - x.quantile(0.25)
    )

    width = 2 * iqr * n ** (-1 / 3)

    if width > 0:

        fd_bins = max(
            1,
            int(np.ceil(
                (x.max() - x.min()) / width
            ))
        )

    else:

        fd_bins = sturges

    return sturges, width, fd_bins


# ==========================================
# 3. STEM AND LEAF
# ==========================================

def create_stem_leaf(series):

    groups = defaultdict(list)

    values = (
        series.dropna()
        .astype(int)
        .sort_values()
    )

    for value in values:

        stem, leaf = divmod(value, 10)

        groups[stem].append(str(leaf))

    lines = []

    for stem, leaves in sorted(groups.items()):

        lines.append(
            f"{stem:>3} | {' '.join(leaves)}"
        )

    return "\n".join(lines)


# ==========================================
# 4. GRAFIK GOSTERME
# ==========================================

def show_figure(fig):

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==========================================
# 5. UNIVARIATE NUMERICAL
# ==========================================

def render_numerical(df):

    st.header("Tek Değişkenli Sayısal Analiz")
    st.write('Univariate Analysis — tek bir sayısal değişkenin dağılımını inceleriz. Örneğin yaşların merkezi değeri ve yayılımı nedir?')
    with st.popover("ℹ️ Açıklama — Tek Değişkenli Sayısal Analiz"):
        st.write('İstatistikler seçilen eğitim sütunundaki eksik olmayan gözlemlerden hesaplanır. Missing ise eksik gözlem sayısıdır.')

    column = st.selectbox(
        "Sayısal değişken",
        NUMERIC_COLUMNS,
        key="eda_numerical"
    )

    stats = calculate_eda_statistics(
        df[column]
    )
    st.caption(f"Kaynak: eğitim kümesindeki {column} sütunu; {stats['Count']} geçerli ve {stats['Missing']} eksik gözlem.")
    meanings = {
        "Count": "Geçerli gözlem sayısı", "Missing": "Eksik gözlem sayısı",
        "Mean": "Aritmetik ortalama", "Median": "Ortadaki değer (P50)",
        "Variance": "Örneklem varyansı (n−1)", "Std": "Örneklem standart sapması",
        "Min": "En küçük değer", "Max": "En büyük değer",
        "Q1": "25. yüzdelik", "Q3": "75. yüzdelik", "IQR": "Q3 − Q1; ortadaki %50'nin yayılımı",
        "Skewness": "Dağılımın asimetrisi", "Kurtosis": "Normal dağılıma göre kuyruk ağırlığı (excess)"
    }

    st.dataframe(
        pd.DataFrame(
            [(key, value, meanings[key]) for key, value in stats.items()],
            columns=["İstatistik", "Değer", "Anlamı"]
        ).round(4),
        hide_index=True
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Skewness",
        f"{stats['Skewness']:.4f}"
    )

    c2.metric(
        "Excess Kurtosis",
        f"{stats['Kurtosis']:.4f}"
    )

    st.latex(
        r"\gamma_1=\frac{m_3}{\sigma^3}"
    )

    st.latex(
        r"\gamma_2=\frac{m_4}{\sigma^4}-3"
    )

    st.caption(
        "Formüller düzeltilmemiş moment "
        "katsayılarını gösterir. Pandas "
        "örneklem düzeltmesi uygular."
    )

    if stats["Skewness"] > 1:

        st.info(
            "Belirgin pozitif çarpıklık."
        )

    elif stats["Skewness"] < -1:

        st.info(
            "Belirgin negatif çarpıklık."
        )

    else:

        st.info(
            "Çarpıklık katsayısının mutlak "
            "değeri 1 veya altında."
        )

    st.caption(
        "1 sınırı pratik bir yorum kuralıdır; "
        "kesin bir istatistiksel test değildir."
    )


# ==========================================
# 6. UNIVARIATE GRAPHICAL
# ==========================================

def render_univariate_graphs(df):

    st.header("Tek Değişkenli Grafikler")
    st.write('Histogram, KDE, Box Plot ve Violin Plot ile tek bir değişkenin dağılımını inceleriz.')
    with st.popover("ℹ️ Açıklama — Tek Değişkenli Grafikler"):
        st.write('Grafikler eksik olmayan eğitim gözlemlerini kullanır; model eğitmez.')

    column = st.selectbox(
        "Sayısal değişken",
        NUMERIC_COLUMNS,
        key="eda_graph_column"
    )

    x = df[column].dropna()

    sturges, width, fd_bins = (
        calculate_bins(x)
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Sturges Bin", sturges, help="Gözlem sayısına göre önerilen histogram aralığı sayısı.")

    c2.metric("FD Width", f"{width:.4f}", help="Freedman–Diaconis: IQR ve gözlem sayısından hesaplanan aralık genişliği.")

    c3.metric("FD Bin", fd_bins, help="Freedman–Diaconis yönteminin önerdiği aralık sayısı.")

    bin_method = st.radio(
        "Histogram aralık yöntemi",
        ["Manual", "Sturges", "FD"],
        horizontal=True
    )

    if bin_method == "Manual":

        bins = st.slider(
            "Bin sayısı",
            2, 80, 20
        )

    elif bin_method == "Sturges":

        bins = sturges

    else:

        bins = fd_bins

    density = st.checkbox(
        "Density ölçeği",
        value=True
    )

    bandwidth = st.slider(
        "KDE bandwidth çarpanı",
        0.2, 3.0, 1.0, 0.1
    )

    st.subheader("Histogram ve KDE")
    st.write('Histogram değerleri aralıklara ayırır; KDE dağılımın yumuşatılmış yoğunluk tahminidir.')
    with st.popover("ℹ️ Açıklama — Histogram ve KDE"):
        st.write('Density seçilirse toplam histogram alanı 1 olur; yükseklik doğrudan yolcu sayısı değildir.')

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.histplot(
        x=x,
        bins=bins,
        stat="density" if density else "count",
        kde=x.nunique() > 1,
        kde_kws={
            "bw_adjust": bandwidth,
            "cut": 0
        },
        ax=ax
    )

    ax.set_xlabel(column)

    show_figure(fig)

    st.subheader("Box Plot ve Violin Plot")
    st.write('Box Plot medyanı, çeyrekleri ve olası aykırı değerleri; Violin Plot ise bunlara ek olarak tahmini yoğunluğun şeklini gösterir.')
    with st.popover("ℹ️ Açıklama — Box Plot ve Violin Plot"):
        st.write('Geniş violin bölgeleri daha yüksek tahmini yoğunluğu temsil eder.')

    c1, c2 = st.columns(2)

    with c1:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        sns.boxplot(
            x=x,
            whis=1.5,
            ax=ax
        )

        ax.set_title("Box Plot")

        show_figure(fig)

    with c2:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        sns.violinplot(
            x=x,
            inner="box",
            cut=0,
            ax=ax
        )

        ax.set_title("Violin Plot")

        show_figure(fig)

    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = x[
        (x < lower) | (x > upper)
    ]

    st.subheader("IQR Aykırı Değer Analizi")
    st.write('Q1 ve Q3 arasındaki fark IQR değeridir. Q1 − 1,5 × IQR ve Q3 + 1,5 × IQR sınırları dışındaki gözlemleri işaretliyoruz.')
    with st.popover("ℹ️ Açıklama — IQR Aykırı Değer Analizi"):
        st.write('Yüksek bilet ücreti gerçek olabilir. Fare değerlerini kesmenin faydası sonraki kontrollü deneylerde ölçülecek.')

    c1, c2, c3 = st.columns(3)

    c1.metric("Alt Sınır", f"{lower:.2f}")

    c2.metric("Üst Sınır", f"{upper:.2f}")

    c3.metric("Aykırı Gözlem", len(outliers))

    st.dataframe(
        df.loc[
            outliers.index,
            ["PassengerId", column, "Survived"]
        ].head(50)
    )

    st.warning(
        "Aykırı değer olması, gözlemin "
        "hatalı olduğunu kanıtlamaz."
    )

    st.subheader("Stem-and-Leaf")
    st.write('Gövde-yaprak gösterimi küçük veri gruplarında dağılımı ve tek tek değerleri birlikte gösterir.')
    with st.popover("ℹ️ Açıklama — Stem-and-Leaf"):
        st.write('Örneğin 2 | 2 6, 22 ve 26 yaşlarını temsil eder. Bu bir model girdisi değildir.')

    st.code(
        create_stem_leaf(
            df["Age"].dropna().head(25)
        )
    )

    st.caption(
        "İlk 25 geçerli yaş gözlemi. "
        "Ondalıklı yaşlar gösterim amacıyla "
        "tam sayıya indirgenmiştir."
    )


# ==========================================
# 7. KATEGORIK ANALIZ
# ==========================================

def render_categorical(df):

    st.header("Kategorik Değişken Analizi")
    st.write('Tek değişkenli kategorik analiz: her kategorinin yolcu sayısını ve toplam içindeki payını inceleriz. Bar Chart sayıları, Pie Chart oranları gösterir.')
    with st.popover("ℹ️ Açıklama — Kategorik Değişken Analizi"):
        st.write('Yüzde = kategori sayısı / eğitim yolcusu sayısı × 100. Eksikler ayrı Missing kategorisidir.')

    column = st.selectbox(
        "Kategorik değişken",
        CATEGORICAL_COLUMNS,
        key="eda_categorical"
    )

    values = (
        df[column]
        .astype("string")
        .fillna("Missing")
    )

    counts = values.value_counts()

    result = pd.DataFrame({
        "Frekans": counts,
        "Yüzde": counts / len(values) * 100
    })

    st.dataframe(result.round(2))

    c1, c2 = st.columns(2)

    with c1:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        counts.plot.bar(ax=ax)

        ax.set_title("Bar Chart")

        ax.set_ylabel("Frekans")

        ax.tick_params(axis="x", rotation=0)

        show_figure(fig)

    with c2:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        counts.plot.pie(
            autopct="%1.1f%%",
            ax=ax
        )

        ax.set_ylabel("")

        ax.set_title("Pie Chart")

        show_figure(fig)


# ==========================================
# 8. BIVARIATE ANALYSIS
# ==========================================

def render_bivariate(df):

    st.header("İki Değişkenli Analiz")
    st.write('Bivariate Analysis — iki değişken arasındaki ilişkiyi inceleriz. Örneğin cinsiyet ile gerçek hayatta kalma durumu.')
    with st.popover("ℹ️ Açıklama — İki Değişkenli Analiz"):
        st.write('Gözlenen ilişki nedensellik veya model başarısı değildir.')

    st.subheader("Scatter Plot")
    st.write('Her nokta bir yolcudur. İki sayısal değişkenin birlikte nasıl değiştiğini ve olası kümeleri gösterir.')
    with st.popover("ℹ️ Açıklama — Scatter Plot"):
        st.write('Örneğin Age ve Fare arasındaki ilişkiyi inceleriz; eksik koordinatlı gözlemler çizilmez.')

    c1, c2 = st.columns(2)

    x_col = c1.selectbox(
        "X ekseni",
        NUMERIC_COLUMNS,
        index=0
    )

    y_col = c2.selectbox(
        "Y ekseni",
        NUMERIC_COLUMNS,
        index=1
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=df,
        x=x_col,
        y=y_col,
        alpha=0.6,
        ax=ax
    )

    show_figure(fig)

    st.subheader("Crosstab")
    st.write('Çapraz tablo iki kategorik değişkenin birlikte görülme sıklığını gösterir. Heatmap aynı tabloyu renklerle görselleştirir.')
    with st.popover("ℹ️ Açıklama — Crosstab"):
        st.write('none: sayı; index: satır içi yüzde; columns: sütun içi yüzde; all: tüm tablo içindeki yüzde. Hayatta kalma oranı için index seçilebilir.')

    row_col = st.selectbox(
        "Satır değişkeni",
        ["Sex", "Pclass", "Embarked"]
    )

    mode = st.radio(
        "Normalize",
        ["none", "index", "columns", "all"],
        horizontal=True
    )

    rows = (
        df[row_col]
        .astype("string")
        .fillna("Missing")
    )

    table = pd.crosstab(
        rows,
        df["Survived"],
        normalize=False if mode == "none" else mode
    )

    if mode != "none":

        table = table * 100

    st.dataframe(table.round(2))

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.heatmap(
        table,
        annot=True,
        fmt="d" if mode == "none" else ".2f",
        cmap="Blues",
        ax=ax
    )

    show_figure(fig)

    st.subheader("Group-wise Statistics")
    st.write('Gruplara göre istatistik: örneğin her bilet sınıfındaki yaş ortalamasını ve medyanını ayrı ayrı hesaplarız.')
    with st.popover("ℹ️ Açıklama — Group-wise Statistics"):
        st.write('Count seçilen sayısal sütundaki geçerli gözlemleri sayar; eksikler hesap dışıdır.')

    group_col = st.selectbox(
        "Gruplandırılacak değişken",
        ["Survived", "Sex", "Pclass"],
        key="eda_group"
    )

    numeric_col = st.selectbox(
        "İstatistiği hesaplanacak değişken",
        NUMERIC_COLUMNS,
        key="eda_group_numeric"
    )

    summary = (
        df.groupby(group_col)[numeric_col]
        .agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max"
        ])
    )

    st.dataframe(summary.round(4))

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.boxplot(
        data=df,
        x=group_col,
        y=numeric_col,
        ax=ax
    )

    show_figure(fig)

    st.subheader("Hayatta Kalma Oranları")
    st.write('Her grubun gerçek hayatta kalan yolcu sayısını o grubun etiketli yolcu sayısına bölüp 100 ile çarpıyoruz. Bunlar model tahmini değildir.')
    with st.popover("ℹ️ Açıklama — Hayatta Kalma Oranları"):
        st.write('Gruplama sütunu eksik olan kayıtlar bu tabloda yer almaz.')

    rates = (
        df.groupby(row_col)["Survived"]
        .agg(["count", "sum", "mean"])
    )

    rates.columns = [
        "Yolcu Sayısı",
        "Hayatta Kalan",
        "Hayatta Kalma Oranı"
    ]

    rates["Hayatta Kalma Oranı"] *= 100

    st.dataframe(rates.round(2))

    st.bar_chart(
        rates["Hayatta Kalma Oranı"]
    )


# ==========================================
# 9. MULTIVARIATE ANALYSIS
# ==========================================

def render_multivariate(df):

    st.header("Çok Değişkenli Analiz")
    st.write('Multivariate Analysis — ikiden fazla değişkeni birlikte inceleriz. Örneğin yaş, ücret, aile büyüklüğü ve hayatta kalma.')
    with st.popover("ℹ️ Açıklama — Çok Değişkenli Analiz"):
        st.write('Birden fazla özelliğin birlikte incelenmesi özellik mühendisliği için fikir verir.')

    st.subheader("Bubble Plot")
    st.write('X: yaş, Y: ücret, renk: gerçek Survived etiketi, nokta büyüklüğü: FamilySize.')
    with st.popover("ℹ️ Açıklama — Bubble Plot"):
        st.write('FamilySize = SibSp + Parch + 1; büyük nokta daha büyük aileyi temsil eder.')

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=df,
        x="Age",
        y="Fare",
        hue="Survived",
        size="FamilySize",
        sizes=(20, 250),
        alpha=0.6,
        ax=ax
    )

    show_figure(fig)

    st.subheader("Faceted Plot")
    st.write('Cinsiyete göre ayrı grafiklerde bilet sınıfının gerçek hayatta kalma oranını karşılaştırırız.')
    with st.popover("ℹ️ Açıklama — Faceted Plot"):
        st.write('Survived 0/1 olduğundan ortalaması gerçek hayatta kalma oranıdır. 0,8 = %80.')

    g = sns.catplot(
        data=df,
        x="Pclass",
        y="Survived",
        col="Sex",
        kind="bar",
        errorbar=None,
        height=4,
        aspect=1.1
    )

    g.set_axis_labels(
        "Yolcu Sınıfı",
        "Hayatta Kalma Oranı"
    )

    g.set(ylim=(0, 1))

    show_figure(g.figure)

    st.subheader("Conditioned Violin Plot")
    st.write('Bilet sınıfı ve gerçek hayatta kalma durumuna göre yaş dağılımlarını karşılaştırırız.')
    with st.popover("ℹ️ Açıklama — Conditioned Violin Plot"):
        st.write('Grafik yaş bilgisi mevcut yolcuları kullanır.')

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.violinplot(
        data=df,
        x="Pclass",
        y="Age",
        hue="Survived",
        inner="box",
        cut=0,
        ax=ax
    )

    show_figure(fig)

    st.subheader("Parallel Coordinates")
    st.write('Her çizgi bir yolcuyu, her dikey eksen bir özelliği temsil eder. Çok boyutlu örüntüleri incelemek için kullanılır.')
    with st.popover("ℹ️ Açıklama — Parallel Coordinates"):
        st.write('Ölçekleme yalnızca seçilen grafik örneklemine uygulanır; model eğitimi için kullanılmaz.')

    columns = [
        "Age",
        "Fare",
        "FamilySize"
    ]

    available = df[
        columns + ["Survived"]
    ].dropna()

    if available.empty:

        st.warning(
            "Grafik için yeterli veri yok."
        )

        return

    sample_count = st.slider(
        "Gösterilecek gözlem sayısı",
        1,
        min(200, len(available)),
        min(50, len(available))
    )

    sample = available.sample(
        n=sample_count,
        random_state=42
    ).copy()

    scaler = MinMaxScaler()

    sample[columns] = scaler.fit_transform(
        sample[columns]
    )

    sample["Survived"] = (
        sample["Survived"].astype(str)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    parallel_coordinates(
        sample,
        class_column="Survived",
        alpha=0.25,
        ax=ax
    )

    show_figure(fig)

    st.caption(
        "Min-Max yalnızca grafik için "
        "uygulandı. Model verisi değiştirilmedi."
    )


# ==========================================
# 10. DONUSUM KARSILASTIRMA
# ==========================================

def render_transform_comparison(df):

    st.header("Dağılım Dönüşümü Karşılaştırması")
    st.write('Log1p = ln(1+x). Büyük pozitif değerleri sıkıştırarak sağa çarpıklığı azaltabilir.')
    with st.popover("ℹ️ Açıklama — Dağılım Dönüşümü Karşılaştırması"):
        st.write('Dağılımın düzelmesi performans artışını garanti etmez. Bu dönüşümün model başarısına katkısı sonraki deneylerde ölçülecek.')

    column = st.selectbox(
        "Değişken",
        ["Fare", "Age"],
        key="eda_transform"
    )

    original = df[column].dropna()

    transformed = np.log1p(original)

    results = pd.DataFrame({
        "Original": calculate_eda_statistics(
            original
        ),
        "Log1p": calculate_eda_statistics(
            transformed
        )
    })

    st.dataframe(results.round(4))

    c1, c2 = st.columns(2)

    with c1:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        sns.histplot(
            original,
            bins=25,
            kde=True,
            ax=ax
        )

        ax.set_title("Original")

        show_figure(fig)

    with c2:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        sns.histplot(
            transformed,
            bins=25,
            kde=True,
            ax=ax
        )

        ax.set_title("Log1p")

        show_figure(fig)

    st.info(
        "Skewness ve Kurtosis değerlerinin "
        "değişimini incele. Daha düşük "
        "çarpıklık, daha iyi model performansını "
        "tek başına garanti etmez."
    )


# ==========================================
# 11. MATEMATIK LABORATUVARI
# ==========================================

def render_math_lab():

    st.header("Skewness ve Kurtosis Hesabı")
    st.write('Bu laboratuvar yapay sayılarla çarpıklık ve kuyruk ağırlığı hesaplamasını öğretir; Titanic modelini eğitmez.')
    with st.popover("ℹ️ Açıklama — Skewness ve Kurtosis Hesabı"):
        st.write('Pandas ve SciPy örneklem düzeltmesi nedeniyle elle hesaplanan değerlerden farklı sonuç verebilir.')

    defaults = [10.0, 10.0, 10.0, 50.0]

    values = []

    for i, value in enumerate(defaults):

        values.append(
            st.number_input(
                f"X{i + 1}",
                value=value,
                key=f"eda_math_{i}"
            )
        )

    x = np.array(values)

    mean = x.mean()

    deviations = x - mean

    m2 = np.mean(deviations ** 2)
    m3 = np.mean(deviations ** 3)
    m4 = np.mean(deviations ** 4)

    st.dataframe(
        pd.DataFrame({
            "X": x,
            "X - Mean": deviations,
            "Kare": deviations ** 2,
            "Küp": deviations ** 3,
            "Dördüncü Kuvvet": deviations ** 4
        }).round(4)
    )

    st.write("Mean:", mean)

    st.write("İkinci merkezi moment:", m2)

    st.write("Üçüncü merkezi moment:", m3)

    st.write("Dördüncü merkezi moment:", m4)

    if m2 == 0:

        st.warning(
            "Varyans sıfır olduğunda "
            "Skewness ve Kurtosis tanımsızdır."
        )

        return

    skewness = m3 / m2 ** 1.5

    excess = m4 / m2 ** 2 - 3

    st.latex(
        rf"\gamma_1="
        rf"\frac{{{m3:.4f}}}"
        rf"{{{m2:.4f}^{{1.5}}}}"
        rf"={skewness:.4f}"
    )

    st.latex(
        rf"\gamma_2="
        rf"\frac{{{m4:.4f}}}"
        rf"{{{m2:.4f}^2}}-3"
        rf"={excess:.4f}"
    )

    comparison = pd.DataFrame({
        "Yöntem": [
            "Elle hesaplama",
            "SciPy bias=True",
            "SciPy bias=False",
            "Pandas"
        ],
        "Skewness": [
            skewness,
            skew(x, bias=True),
            skew(x, bias=False),
            pd.Series(x).skew()
        ],
        "Excess Kurtosis": [
            excess,
            kurtosis(x, fisher=True, bias=True),
            kurtosis(x, fisher=True, bias=False),
            pd.Series(x).kurt()
        ]
    })

    st.dataframe(
        comparison.round(4),
        hide_index=True
    )


# ==========================================
# 12. HAFTALIK OZET
# ==========================================

def render_summary():

    st.header("Haftalık Özet")
    st.write('EDA bir makine öğrenmesi algoritması değildir. Veri hazırlama ve özellik seçimi kararlarını destekleyen keşif sürecidir.')
    with st.popover("ℹ️ Açıklama — Haftalık Özet"):
        st.write('EDA bulguları doğrulama deneyleriyle sınanmalıdır.')

    summary = pd.DataFrame({
        "Yöntem": [
            "Skewness",
            "Kurtosis",
            "Histogram",
            "KDE",
            "Box Plot",
            "Violin Plot",
            "Bar / Pie",
            "Stem-and-Leaf",
            "Scatter Plot",
            "Bubble Plot",
            "Crosstab",
            "Group-wise Statistics",
            "Heatmap",
            "Faceted Plot",
            "Parallel Coordinates"
        ],
        "Amaç": [
            "Dağılımın asimetrisini ölçmek",
            "Büyük sapmaları incelemek",
            "Sayısal dağılımı göstermek",
            "Yoğunluk tahmini",
            "Çeyreklik ve aykırı değer analizi",
            "Dağılım şeklini karşılaştırmak",
            "Kategorik dağılımları göstermek",
            "Küçük veride değerleri korumak",
            "İki sayısal değişkeni incelemek",
            "Ek değişkeni boyutla göstermek",
            "Kategorik ilişkileri incelemek",
            "Gruplara göre istatistik hesaplamak",
            "Tabloları renklerle göstermek",
            "Grupları ayrı grafiklerde incelemek",
            "Çok boyutlu gözlemleri incelemek"
        ]
    })

    st.dataframe(
        summary,
        hide_index=True
    )

    st.success(
        "EDA laboratuvarı hazır. "
        "Model eğitimi henüz yapılmadı."
    )


# ==========================================
# 13. STREAMLIT ANA EKRAN
# ==========================================

def render(df):

    st.title(
        "Hafta 05 - Keşifsel Veri Analizi (EDA)"
    )
    st.caption('Ders akışındaki yeri: Grafikler veri hakkında ipucu verir; tek başına model seçimi sağlamaz.')

    st.markdown("""
    **EDA: Exploratory Data Analysis (Keşifsel Veri Analizi)**

    Model eğitiminden önce veri setini istatistikler ve grafiklerle inceleyerek anlamlandırma sürecidir.

    **Neden EDA yapıyoruz?**
    - Verinin dağılımını, eksik ve aykırı değerleri anlamak.
    - Değişkenler arasındaki ilişkileri keşfetmek.
    - Model eğitiminde faydalı olabilecek özellikleri belirlemek.
    - Ön işleme yöntemlerine bilinçli karar vermek.

    **Bu haftada model eğitilmiyor.**
    """)
    st.dataframe(pd.DataFrame([
        ("Univariate (Tek değişkenli)", "Bir değişken", "Yaş dağılımı"),
        ("Bivariate (İki değişkenli)", "İki değişken", "Cinsiyet ve hayatta kalma"),
        ("Multivariate (Çok değişkenli)", "İkiden fazla değişken", "Cinsiyet, sınıf ve hayatta kalma")
    ], columns=["Analiz türü", "Amaç", "Titanic örneği"]), hide_index=True)
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write("Örneğin Fare dağılımı log dönüşümünü denemek için, grup farkları ise özellik seçimi için fikir verir. EDA tek başına performans artışını veya nedenselliği kanıtlamaz.")
    st.caption("EDA bulguları sonraki haftalarda eğitim ve doğrulama deneyleriyle değerlendirilir.")

    train_df, test_df = split_data(df)

    eda_df = train_df.copy()

    eda_df["FamilySize"] = (
        eda_df["SibSp"]
        + eda_df["Parch"]
        + 1
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Toplam Veri", len(df), help="train.csv içindeki toplam etiketli yolcu sayısı.")

    c2.metric("EDA Eğitim Verisi", len(eda_df), help="Analiz edilen %80 eğitim alt kümesi.")

    c3.metric("Ayrılan Test", len(test_df), help="EDA dışında tutulan %20 bağımsız yerel test kümesi; Kaggle test.csv değildir.")

    st.info(
        "Analiz yalnızca eğitim alt kümesinde "
        "yapılıyor. Ham veri ve yerel test "
        "verisi değiştirilmiyor."
    )

    sections = {
        "Sayısal İstatistik": render_numerical,
        "Histogram / KDE / Box": render_univariate_graphs,
        "Kategorik Analiz": render_categorical,
        "İki Değişkenli (Bivariate)": render_bivariate,
        "Çok Değişkenli (Multivariate)": render_multivariate,
        "Dönüşüm Karşılaştırma": render_transform_comparison,
        "Matematik Laboratuvarı": None,
        "Haftalık Özet": None
    }

    selected = st.radio(
        "Analiz Bölümü",
        list(sections.keys()),
        horizontal=True
    )

    if selected == "Matematik Laboratuvarı":

        render_math_lab()

    elif selected == "Haftalık Özet":

        render_summary()

    else:

        sections[selected](eda_df)
