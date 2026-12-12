
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import (
    pearsonr,
    spearmanr,
    kendalltau,
    pointbiserialr,
    chi2_contingency
)

from sklearn.linear_model import LinearRegression
from src.week04_transformations import split_data


NUMERIC_COLUMNS = [
    "Age",
    "Fare",
    "SibSp",
    "Parch",
    "FamilySize"
]

CATEGORICAL_COLUMNS = [
    "Sex",
    "Pclass",
    "Embarked",
    "Survived"
]


# ==========================================
# 1. GRAFIK YARDIMCI FONKSIYONU
# ==========================================

def show_figure(fig):

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# 2. KOVARYANS
# ==========================================

def render_covariance(df):

    st.header("Covariance - Kovaryans")

    st.latex(
        r"Cov(X,Y)="
        r"\frac{\sum_{i=1}^{n}"
        r"(x_i-\bar{x})(y_i-\bar{y})}{n-1}"
    )

    c1, c2 = st.columns(2)

    x_col = c1.selectbox(
        "X değişkeni",
        NUMERIC_COLUMNS,
        index=0,
        key="cov_x"
    )

    y_col = c2.selectbox(
        "Y değişkeni",
        NUMERIC_COLUMNS,
        index=1,
        key="cov_y"
    )

    data = df[[x_col, y_col]].dropna()

    x = data.iloc[:, 0]
    y = data.iloc[:, 1]

    if len(data) < 2:
        st.warning("Yeterli gözlem bulunamadı.")
        return

    covariance = x.cov(y)

    c1, c2, c3 = st.columns(3)

    c1.metric("X Varyansı", f"{x.var():.4f}")
    c2.metric("Y Varyansı", f"{y.var():.4f}")
    c3.metric("Kovaryans", f"{covariance:.4f}")

    if covariance > 0:
        st.info("Pozitif yönlü birlikte değişim.")

    elif covariance < 0:
        st.info("Negatif yönlü birlikte değişim.")

    else:
        st.info("Kovaryans sıfır.")

    st.caption(
        "Kovaryansın büyüklüğü değişkenlerin "
        "ölçü birimlerinden etkilenir."
    )

    calculation = pd.DataFrame({
        "X": x,
        "Y": y,
        "X - Mean": x - x.mean(),
        "Y - Mean": y - y.mean(),
        "Çarpım": (
            (x - x.mean()) * (y - y.mean())
        )
    })

    st.subheader("Hesaplama Tablosu")

    st.dataframe(calculation.head(20).round(4))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(x, y, alpha=0.5)

    ax.axvline(
        x.mean(),
        color="red",
        linestyle="--",
        label="X Mean"
    )

    ax.axhline(
        y.mean(),
        color="green",
        linestyle="--",
        label="Y Mean"
    )

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.legend()

    show_figure(fig)


# ==========================================
# 3. KOVARYANS MATRISI
# ==========================================

def render_covariance_matrix(df):

    st.header("Covariance Matrix")

    columns = st.multiselect(
        "Değişkenler",
        NUMERIC_COLUMNS,
        default=["Age", "Fare", "SibSp", "Parch"],
        key="cov_matrix_columns"
    )

    if len(columns) < 2:

        st.warning("En az iki değişken seçiniz.")
        return

    data = df[columns].dropna()

    if len(data) < 2:

        st.warning("Yeterli gözlem bulunamadı.")
        return

    matrix = data.to_numpy()

    centered = matrix - matrix.mean(axis=0)

    covariance_manual = (
        centered.T @ centered
    ) / (len(centered) - 1)

    covariance_pandas = data.cov()

    st.latex(
        r"S=\frac{X_c^T X_c}{n-1}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Gözlem", len(data))
    c2.metric("Değişken", len(columns))

    c3.metric(
        "Matris Boyutu",
        f"{len(columns)} x {len(columns)}"
    )

    st.subheader("Orijinal Veri Matrisi")

    st.dataframe(data.head(10))

    st.subheader("Merkezlenmiş Veri Matrisi")

    st.dataframe(
        pd.DataFrame(
            centered,
            columns=columns
        ).head(10).round(4)
    )

    st.subheader("Matematiksel Kovaryans Matrisi")

    st.dataframe(
        pd.DataFrame(
            covariance_manual,
            index=columns,
            columns=columns
        ).round(4)
    )

    st.subheader("Pandas Kovaryans Matrisi")

    st.dataframe(
        covariance_pandas.round(4)
    )

    if np.allclose(
        covariance_manual,
        covariance_pandas.to_numpy()
    ):

        st.success(
            "Matematiksel hesaplama ve "
            "Pandas sonuçları eşleşiyor."
        )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(
        covariance_pandas,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    show_figure(fig)

    st.info(
        "Köşegen değerler varyans, diğer "
        "değerler kovaryanstır. Bu matris "
        "PCA algoritmasının temelini oluşturur."
    )


# ==========================================
# 4. PEARSON / SPEARMAN / KENDALL
# ==========================================

def render_correlation_methods(df):

    st.header("Korelasyon Yöntemleri")

    c1, c2 = st.columns(2)

    x_col = c1.selectbox(
        "X değişkeni",
        NUMERIC_COLUMNS,
        index=0,
        key="corr_x"
    )

    y_col = c2.selectbox(
        "Y değişkeni",
        NUMERIC_COLUMNS,
        index=1,
        key="corr_y"
    )

    data = df[[x_col, y_col]].dropna()

    x = data.iloc[:, 0]
    y = data.iloc[:, 1]

    if (
        len(data) < 3
        or x.nunique() < 2
        or y.nunique() < 2
    ):

        st.warning(
            "Korelasyon için yeterli "
            "değişkenlik bulunamadı."
        )

        return

    pearson_value, pearson_p = pearsonr(x, y)

    spearman_value, spearman_p = spearmanr(x, y)

    kendall_value, kendall_p = kendalltau(x, y)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Pearson",
        f"{pearson_value:.4f}"
    )

    c2.metric(
        "Spearman",
        f"{spearman_value:.4f}"
    )

    c3.metric(
        "Kendall",
        f"{kendall_value:.4f}"
    )

    results = pd.DataFrame({
        "Yöntem": [
            "Pearson",
            "Spearman",
            "Kendall"
        ],
        "Korelasyon": [
            pearson_value,
            spearman_value,
            kendall_value
        ],
        "P-Value": [
            pearson_p,
            spearman_p,
            kendall_p
        ],
        "Ölçtüğü İlişki": [
            "Doğrusal ilişki",
            "Monoton ilişki",
            "Sıralama uyumu"
        ]
    })

    st.dataframe(
        results,
        hide_index=True
    )

    st.subheader("Matematiksel Formüller")

    st.markdown("**Pearson**")

    st.latex(
        r"r=\frac{Cov(X,Y)}{s_xs_y}"
    )

    st.markdown("**Spearman**")

    st.latex(
        r"\rho=Corr(Rank(X),Rank(Y))"
    )

    st.latex(
        r"\rho=1-\frac{6\sum d_i^2}"
        r"{n(n^2-1)}"
    )

    st.caption(
        "İkinci Spearman formülü eşit "
        "sıralamalar bulunmadığında geçerlidir."
    )

    st.markdown("**Kendall Tau-b**")

    st.latex(
        r"\tau_b="
        r"\frac{C-D}"
        r"{\sqrt{(C+D+T_x)(C+D+T_y)}}"
    )

    st.subheader("Scatter Plot")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.regplot(
        x=x,
        y=y,
        scatter_kws={"alpha": 0.4},
        line_kws={"color": "red"},
        ci=None,
        ax=ax
    )

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)

    show_figure(fig)

    st.subheader("Spearman Sıralama Tablosu")
    st.caption('Sıralamalar üzerinden monoton ilişkiyi ölçer.')

    ranks = pd.DataFrame({
        "X": x,
        "Y": y,
        "Rank X": x.rank(method="average"),
        "Rank Y": y.rank(method="average")
    })

    ranks["Rank Difference"] = (
        ranks["Rank X"] - ranks["Rank Y"]
    )

    ranks["Difference Squared"] = (
        ranks["Rank Difference"] ** 2
    )

    st.dataframe(ranks.head(30).round(4))

    st.caption(
        "P-value değerleri keşif amaçlıdır. "
        "Hipotez testlerini Hafta 12'de "
        "ayrıntılı inceleyeceğiz."
    )


# ==========================================
# 5. KORELASYON MATRISI
# ==========================================

def render_correlation_matrix(df):

    st.header("Correlation Matrix")

    data = df.copy()

    data["SexEncoded"] = data["Sex"].map({
        "male": 0,
        "female": 1
    })

    available_columns = [
        "Age",
        "Fare",
        "SibSp",
        "Parch",
        "FamilySize",
        "Pclass",
        "SexEncoded",
        "Survived"
    ]

    columns = st.multiselect(
        "Analiz edilecek değişkenler",
        available_columns,
        default=available_columns,
        key="corr_matrix_columns"
    )

    method = st.radio(
        "Korelasyon yöntemi",
        ["pearson", "spearman", "kendall"],
        horizontal=True,
        key="matrix_method"
    )

    if len(columns) < 2:

        st.warning("En az iki değişken seçiniz.")
        return

    missing_method = st.radio(
        "Eksik değer yaklaşımı",
        [
            "Pairwise - Her çift için geçerli gözlemler",
            "Listwise - Ortak eksiksiz gözlemler"
        ]
    )

    selected_data = data[columns]

    if missing_method.startswith("Listwise"):

        selected_data = selected_data.dropna()

    correlation = selected_data.corr(
        method=method,
        min_periods=3
    )

    st.dataframe(correlation.round(4))

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax
    )

    show_figure(fig)

    st.subheader("Gözlem Sayısı Matrisi")

    valid = selected_data.notna().astype(int)

    pair_counts = valid.T @ valid

    st.dataframe(pair_counts)

    if "Survived" in columns:

        st.subheader(
            "Target ile Korelasyon Sıralaması"
        )

        target_corr = (
            correlation["Survived"]
            .drop("Survived")
            .dropna()
        )

        target_corr = target_corr.loc[
            target_corr.abs()
            .sort_values(ascending=False)
            .index
        ]

        result = pd.DataFrame({
            "Correlation": target_corr,
            "Absolute Correlation": target_corr.abs()
        })

        st.dataframe(result.round(4))

        st.bar_chart(
            target_corr,
            horizontal=True
        )

    st.caption(
        "Pclass sıralı kategorik değişkendir. "
        "Pearson ile sayısal kod üzerinden "
        "hesaplanan ilişki dikkatli yorumlanmalıdır."
    )

    st.warning(
        "Düşük korelasyon, bir özelliğin "
        "model için gereksiz olduğunu kanıtlamaz."
    )


# ==========================================
# 6. POINT BISERIAL CORRELATION
# ==========================================

def render_point_biserial(df):

    st.header("Point-Biserial Correlation")

    numeric_col = st.selectbox(
        "Sayısal değişken",
        NUMERIC_COLUMNS,
        key="point_biserial_numeric"
    )

    binary_col = st.selectbox(
        "İkili değişken",
        ["Survived", "Sex"],
        key="point_biserial_binary"
    )

    data = df.copy()

    if binary_col == "Sex":

        data["Sex"] = data["Sex"].map({
            "male": 0,
            "female": 1
        })

    data = data[
        [numeric_col, binary_col]
    ].dropna()

    if (
        len(data) < 3
        or data[binary_col].nunique() != 2
        or data[numeric_col].nunique() < 2
    ):

        st.warning("Yeterli değişkenlik bulunamadı.")
        return

    coefficient, p_value = pointbiserialr(
        data[binary_col],
        data[numeric_col]
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Point-Biserial",
        f"{coefficient:.4f}"
    )

    c2.metric(
        "P-Value",
        f"{p_value:.4e}"
    )

    st.latex(
        r"r_{pb}="
        r"\frac{M_1-M_0}{s_y}"
        r"\sqrt{\frac{n_0n_1}{n(n-1)}}"
    )

    st.caption(
        "Formülde s_y örneklem standart sapmasıdır."
    )

    summary = data.groupby(binary_col)[
        numeric_col
    ].agg([
        "count",
        "mean",
        "median",
        "std"
    ])

    st.dataframe(summary.round(4))

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(
        data=data,
        x=binary_col,
        y=numeric_col,
        ax=ax
    )

    show_figure(fig)

    st.info(
        "Point-Biserial, 0 ve 1 olarak "
        "kodlanmış ikili bir değişken ile "
        "sayısal değişken arasındaki Pearson "
        "korelasyonuna eşdeğerdir."
    )


# ==========================================
# 7. CHI SQUARE VE CRAMER'S V
# ==========================================

def calculate_cramers_v(table):

    chi2, p_value, dof, expected = (
        chi2_contingency(
            table,
            correction=False
        )
    )

    n = table.to_numpy().sum()

    rows, cols = table.shape

    denominator = n * min(
        rows - 1,
        cols - 1
    )

    cramers_v = (
        np.sqrt(chi2 / denominator)
        if denominator > 0
        else np.nan
    )

    return (
        chi2,
        p_value,
        dof,
        expected,
        cramers_v
    )


def render_categorical_relationship(df):

    st.header("Chi-Square ve Cramér's V")

    c1, c2 = st.columns(2)

    row_col = c1.selectbox(
        "Birinci kategorik değişken",
        CATEGORICAL_COLUMNS,
        index=0,
        key="chi_row"
    )

    col_col = c2.selectbox(
        "İkinci kategorik değişken",
        CATEGORICAL_COLUMNS,
        index=3,
        key="chi_col"
    )

    if row_col == col_col:

        st.warning("Farklı değişkenler seçiniz.")
        return

    table = pd.crosstab(
        df[row_col],
        df[col_col]
    )

    if min(table.shape) < 2:

        st.warning("Yeterli kategori bulunamadı.")
        return

    chi2, p_value, dof, expected, v = (
        calculate_cramers_v(table)
    )

    st.subheader("Observed Frequencies")

    st.dataframe(table)

    expected_df = pd.DataFrame(
        expected,
        index=table.index,
        columns=table.columns
    )

    st.subheader("Expected Frequencies")

    st.dataframe(expected_df.round(4))

    st.latex(
        r"E_{ij}="
        r"\frac{RowTotal_i \times ColumnTotal_j}{N}"
    )

    st.latex(
        r"\chi^2="
        r"\sum\frac{(O_{ij}-E_{ij})^2}{E_{ij}}"
    )

    st.latex(
        r"V=\sqrt{\frac{\chi^2}"
        r"{n\cdot\min(r-1,c-1)}}"
    )

    contributions = (
        (table - expected_df) ** 2
    ) / expected_df

    st.subheader("Chi-Square Katkı Matrisi")

    st.dataframe(contributions.round(4))

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Chi-Square", f"{chi2:.4f}")

    c2.metric("P-Value", f"{p_value:.4e}")

    c3.metric("Serbestlik Derecesi", dof)

    c4.metric("Cramér's V", f"{v:.4f}")

    alpha = st.selectbox(
        "Anlamlılık düzeyi",
        [0.01, 0.05, 0.10],
        index=1
    )

    st.write(
        "H₀: İki kategorik değişken bağımsızdır."
    )

    st.write(
        "H₁: İki kategorik değişken bağımsız değildir."
    )

    if (expected < 5).any():

        st.warning(
            "Bazı beklenen frekanslar 5'in altında. "
            "Chi-Square yaklaşımının geçerliliği "
            "ayrıca değerlendirilmelidir."
        )

    if p_value < alpha:

        st.success("H₀ reddedilir.")

    else:

        st.info("H₀ reddedilemez.")

    st.caption(
        "Yates düzeltmesi uygulanmadı. "
        "Test, bağımsız gözlem varsayımına dayanır. "
        "Titanic'teki aile ve ortak bilet grupları "
        "bu varsayımı etkileyebilir."
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        table,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    show_figure(fig)

    st.subheader("Cramér's V Matrisi")

    matrix = pd.DataFrame(
        np.nan,
        index=CATEGORICAL_COLUMNS,
        columns=CATEGORICAL_COLUMNS
    )

    for first in CATEGORICAL_COLUMNS:

        for second in CATEGORICAL_COLUMNS:

            if first == second:

                matrix.loc[first, second] = 1.0

            else:

                cross = pd.crosstab(
                    df[first],
                    df[second]
                )

                if min(cross.shape) >= 2:

                    matrix.loc[first, second] = (
                        calculate_cramers_v(cross)[4]
                    )

    st.dataframe(matrix.round(4))

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        ax=ax
    )

    show_figure(fig)


# ==========================================
# 8. MULTICOLLINEARITY VE VIF
# ==========================================

def calculate_vif(data):

    results = []

    for column in data.columns:

        y = data[column]

        X = data.drop(columns=[column])

        if y.nunique() < 2:

            results.append({
                "Feature": column,
                "R2": np.nan,
                "VIF": np.nan
            })

            continue

        model = LinearRegression()

        model.fit(X, y)

        r2 = model.score(X, y)

        vif = (
            np.inf
            if np.isclose(
                r2,
                1,
                atol=1e-12,
                rtol=0
            )
            else 1 / (1 - r2)
        )

        results.append({
            "Feature": column,
            "R2": r2,
            "VIF": vif
        })

    return pd.DataFrame(results)


def render_multicollinearity(df):

    st.header("Multicollinearity ve VIF")
    st.caption('Bir özelliğin diğerleriyle doğrusal bağımlılığını inceler.')

    st.latex(
        r"VIF_j=\frac{1}{1-R_j^2}"
    )

    columns = st.multiselect(
        "Bağımsız değişkenler",
        NUMERIC_COLUMNS,
        default=NUMERIC_COLUMNS,
        key="vif_columns"
    )

    if len(columns) < 2:

        st.warning("En az iki değişken seçiniz.")
        return

    data = df[columns].dropna()

    if len(data) <= len(columns):

        st.warning("Yeterli gözlem bulunamadı.")
        return

    result = calculate_vif(data)

    result["Yorum"] = result["VIF"].apply(
        lambda value:
        "Tanımsız" if pd.isna(value)
        else "Tam doğrusal bağlantı"
        if np.isinf(value)
        else "Yüksek bağlantı"
        if value >= 10
        else "Dikkat edilmeli"
        if value >= 5
        else "Düşük bağlantı"
    )

    st.dataframe(
        result.round(4),
        hide_index=True
    )

    finite = result[
        np.isfinite(result["VIF"])
    ]

    if not finite.empty:

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.barplot(
            data=finite,
            x="Feature",
            y="VIF",
            ax=ax
        )

        ax.axhline(
            5,
            color="orange",
            linestyle="--",
            label="VIF = 5"
        )

        ax.axhline(
            10,
            color="red",
            linestyle="--",
            label="VIF = 10"
        )

        ax.legend()

        show_figure(fig)

    if np.isinf(result["VIF"]).any():

        st.warning(
            "Bazı değişkenlerde tam doğrusal "
            "bağlantı tespit edildi."
        )

    st.subheader("Titanic FamilySize İlişkisi")

    st.latex(
        r"FamilySize=SibSp+Parch+1"
    )

    st.dataframe(
        df[
            ["SibSp", "Parch", "FamilySize"]
        ].head(15)
    )

    st.info(
        "FamilySize, SibSp ve Parch kullanılarak "
        "hesaplandığı için üç değişken birlikte "
        "kullanıldığında tam doğrusal bağlantı oluşur."
    )

    st.caption(
        "VIF 5 ve 10 sınırları pratik yorum "
        "kurallarıdır. Özellikler otomatik "
        "olarak silinmez."
    )


# ==========================================
# 9. INTERAKTIF KORELASYON LABORATUVARI
# ==========================================

def render_correlation_lab():

    st.header("Korelasyon Deney Laboratuvarı")

    relationship = st.selectbox(
        "İlişki türü",
        [
            "Pozitif Doğrusal",
            "Negatif Doğrusal",
            "Monoton Doğrusal Olmayan",
            "U Şeklinde İlişki",
            "Rastgele İlişki"
        ]
    )

    noise = st.slider(
        "Gürültü miktarı",
        0.0,
        5.0,
        0.0,
        0.1
    )

    outlier_enabled = st.checkbox(
        "Aykırı değer ekle"
    )

    rng = np.random.default_rng(42)

    x = np.linspace(-5, 5, 50)

    if relationship == "Pozitif Doğrusal":

        y = 2 * x

    elif relationship == "Negatif Doğrusal":

        y = -2 * x

    elif relationship == "Monoton Doğrusal Olmayan":

        y = x ** 3

    elif relationship == "U Şeklinde İlişki":

        y = x ** 2

    else:

        y = rng.normal(0, 3, len(x))

    y = y + rng.normal(
        0,
        noise,
        len(x)
    )

    if outlier_enabled:

        outlier = st.slider(
            "Aykırı değerin Y koordinatı",
            -200,
            200,
            100
        )

        x = np.append(x, 5)

        y = np.append(y, outlier)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Pearson",
        f"{pearsonr(x, y)[0]:.4f}"
    )

    c2.metric(
        "Spearman",
        f"{spearmanr(x, y)[0]:.4f}"
    )

    c3.metric(
        "Kendall",
        f"{kendalltau(x, y)[0]:.4f}"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        x,
        y,
        alpha=0.7,
        label="Gözlemler"
    )

    if outlier_enabled:

        ax.scatter(
            x[-1],
            y[-1],
            color="red",
            s=100,
            label="Aykırı değer"
        )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()

    show_figure(fig)

    st.caption(
        "Bu bölüm sentetik verilerle çalışır. "
        "Titanic verisini değiştirmez."
    )


# ==========================================
# 10. MATEMATIK LABORATUVARI
# ==========================================

def render_math_lab():

    st.header("Elle Kovaryans ve Korelasyon Hesabı")

    defaults = pd.DataFrame({
        "X": [2.0, 4.0, 6.0, 8.0, 10.0],
        "Y": [50.0, 60.0, 65.0, 80.0, 95.0]
    })

    edited = st.data_editor(
        defaults,
        num_rows="dynamic",
        hide_index=True,
        key="correlation_math_editor"
    )

    edited = edited.apply(
        pd.to_numeric,
        errors="coerce"
    ).dropna()

    if len(edited) < 3:

        st.warning("En az üç gözlem giriniz.")
        return

    x = edited["X"].to_numpy()
    y = edited["Y"].to_numpy()

    n = len(x)

    mean_x = x.mean()
    mean_y = y.mean()

    dx = x - mean_x
    dy = y - mean_y

    calculation = pd.DataFrame({
        "X": x,
        "Y": y,
        "X - Mean X": dx,
        "Y - Mean Y": dy,
        "dx²": dx ** 2,
        "dy²": dy ** 2,
        "dx × dy": dx * dy
    })

    st.subheader("Adım 1 - Ortalama")

    c1, c2 = st.columns(2)

    c1.metric("Mean X", f"{mean_x:.4f}")
    c2.metric("Mean Y", f"{mean_y:.4f}")

    st.subheader("Adım 2 - Sapmalar")

    st.dataframe(
        calculation.round(4),
        hide_index=True
    )

    sum_x2 = np.sum(dx ** 2)

    sum_y2 = np.sum(dy ** 2)

    sum_xy = np.sum(dx * dy)

    st.write("Σ dx²:", sum_x2)
    st.write("Σ dy²:", sum_y2)
    st.write("Σ dx × dy:", sum_xy)

    st.subheader("Adım 3 - Varyans")

    variance_x = sum_x2 / (n - 1)

    variance_y = sum_y2 / (n - 1)

    st.latex(
        rf"s_x^2="
        rf"\frac{{{sum_x2:.4f}}}{{{n-1}}}"
        rf"={variance_x:.4f}"
    )

    st.latex(
        rf"s_y^2="
        rf"\frac{{{sum_y2:.4f}}}{{{n-1}}}"
        rf"={variance_y:.4f}"
    )

    st.subheader("Adım 4 - Standart Sapma")

    std_x = np.sqrt(variance_x)

    std_y = np.sqrt(variance_y)

    st.latex(
        rf"s_x=\sqrt{{{variance_x:.4f}}}"
        rf"={std_x:.4f}"
    )

    st.latex(
        rf"s_y=\sqrt{{{variance_y:.4f}}}"
        rf"={std_y:.4f}"
    )

    st.subheader("Adım 5 - Kovaryans")

    covariance = sum_xy / (n - 1)

    st.latex(
        rf"Cov(X,Y)="
        rf"\frac{{{sum_xy:.4f}}}{{{n-1}}}"
        rf"={covariance:.4f}"
    )

    st.subheader("Adım 6 - Kovaryans Matrisi")

    covariance_matrix = np.array([
        [variance_x, covariance],
        [covariance, variance_y]
    ])

    st.dataframe(
        pd.DataFrame(
            covariance_matrix,
            index=["X", "Y"],
            columns=["X", "Y"]
        ).round(4)
    )

    if std_x == 0 or std_y == 0:

        st.warning(
            "Standart sapma sıfır olduğunda "
            "korelasyon tanımsızdır."
        )

        return

    st.subheader("Adım 7 - Pearson")
    st.caption('Doğrusal ilişkinin yönünü ve gücünü ölçer; nedensellik göstermez.')

    pearson_manual = covariance / (
        std_x * std_y
    )

    st.latex(
        rf"r="
        rf"\frac{{{covariance:.4f}}}"
        rf"{{{std_x:.4f}\times{std_y:.4f}}}"
        rf"={pearson_manual:.4f}"
    )

    st.subheader("Adım 8 - Spearman")
    st.caption('Sıralamalar üzerinden monoton ilişkiyi ölçer.')

    rank_x = pd.Series(x).rank(
        method="average"
    )

    rank_y = pd.Series(y).rank(
        method="average"
    )

    d = rank_x - rank_y

    rank_table = pd.DataFrame({
        "X": x,
        "Y": y,
        "Rank X": rank_x,
        "Rank Y": rank_y,
        "d": d,
        "d²": d ** 2
    })

    st.dataframe(
        rank_table,
        hide_index=True
    )

    sum_d2 = (d ** 2).sum()

    spearman_manual = rank_x.corr(rank_y)

    if (
        len(np.unique(x)) == n
        and len(np.unique(y)) == n
    ):

        st.latex(
            rf"\rho=1-"
            rf"\frac{{6\times{sum_d2:.4f}}}"
            rf"{{{n}({n}^2-1)}}"
            rf"={spearman_manual:.4f}"
        )

    else:

        st.info(
            "Eşit sıralamalar bulunduğu için "
            "sıraların Pearson korelasyonu kullanıldı."
        )

    st.subheader("Adım 9 - Kendall Tau-b")

    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0

    for i in range(n):

        for j in range(i + 1, n):

            sign_x = np.sign(x[i] - x[j])

            sign_y = np.sign(y[i] - y[j])

            product = sign_x * sign_y

            if product > 0:

                concordant += 1

            elif product < 0:

                discordant += 1

            elif sign_x == 0 and sign_y != 0:

                ties_x += 1

            elif sign_y == 0 and sign_x != 0:

                ties_y += 1

    denominator = np.sqrt(
        (concordant + discordant + ties_x)
        * (concordant + discordant + ties_y)
    )

    kendall_manual = (
        (concordant - discordant) / denominator
        if denominator > 0
        else np.nan
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Concordant", concordant)

    c2.metric("Discordant", discordant)

    c3.metric("Ties X", ties_x)

    c4.metric("Ties Y", ties_y)

    st.latex(
        rf"\tau_b="
        rf"\frac{{{concordant}-{discordant}}}"
        rf"{{{denominator:.4f}}}"
        rf"={kendall_manual:.4f}"
    )

    st.subheader("Matematik ve Python Karşılaştırması")

    comparison = pd.DataFrame({
        "Yöntem": [
            "Covariance",
            "Pearson",
            "Spearman",
            "Kendall"
        ],
        "Matematiksel Hesap": [
            covariance,
            pearson_manual,
            spearman_manual,
            kendall_manual
        ],
        "Python": [
            np.cov(x, y, ddof=1)[0, 1],
            pearsonr(x, y)[0],
            spearmanr(x, y)[0],
            kendalltau(x, y)[0]
        ]
    })

    st.dataframe(
        comparison.round(6),
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(x, y, s=80)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    show_figure(fig)


# ==========================================
# 11. HAFTALIK OZET
# ==========================================

def render_summary():

    st.header("Hafta 06 - Haftalık Özet")

    summary = pd.DataFrame({
        "Yöntem": [
            "Covariance",
            "Covariance Matrix",
            "Pearson",
            "Spearman",
            "Kendall",
            "Point-Biserial",
            "Chi-Square",
            "Cramér's V",
            "Correlation Matrix",
            "Heatmap",
            "Multicollinearity",
            "VIF",
            "Feature Selection",
            "PCA"
        ],
        "Kullanım Durumu": [
            "Kullanıldı",
            "Kullanıldı",
            "Kullanıldı",
            "Kullanıldı",
            "Karşılaştırma",
            "Kullanıldı",
            "Ön analiz",
            "Kullanıldı",
            "Kullanıldı",
            "Kullanıldı",
            "Kullanıldı",
            "Kullanıldı",
            "Henüz yapılmadı",
            "Hafta 07"
        ],
        "Projedeki Amaç": [
            "Birlikte değişim yönünü incelemek",
            "PCA için matematiksel temel",
            "Doğrusal ilişkileri ölçmek",
            "Monoton ilişkileri ölçmek",
            "Sıralama uyumunu karşılaştırmak",
            "Sayısal ve ikili değişken ilişkisi",
            "Kategorik bağımsızlığı incelemek",
            "Kategorik ilişki gücünü ölçmek",
            "Tüm değişken ilişkilerini görmek",
            "Matrisleri görselleştirmek",
            "Bağımlı girdileri belirlemek",
            "Doğrusal bağlantıyı ölçmek",
            "Sonraki hafta değerlendirilecek",
            "Boyut indirgeme"
        ]
    })

    st.dataframe(
        summary,
        hide_index=True
    )

    st.subheader("Titanic Proje Kararları")

    decisions = pd.DataFrame({
        "Değişken": [
            "Age",
            "Fare",
            "Sex",
            "Pclass",
            "Embarked",
            "SibSp",
            "Parch",
            "FamilySize",
            "PassengerId"
        ],
        "Karar": [
            "Target ilişkisi incelenecek",
            "Pearson ve Spearman karşılaştırılacak",
            "İkili kodlama ve kategorik analiz",
            "Sıralı kategorik ilişki",
            "Cramér's V ile analiz",
            "FamilySize ile bağlantı incelenecek",
            "FamilySize ile bağlantı incelenecek",
            "Feature Engineering adayı",
            "Kimlik alanı, analize dahil edilmedi"
        ]
    })

    st.dataframe(
        decisions,
        hide_index=True
    )

    st.info(
        "Bu hafta hiçbir özellik otomatik "
        "olarak silinmedi. Nihai özellik seçimi "
        "model doğrulamasıyla değerlendirilecek."
    )

    st.success(
        "Sıradaki ders: Hafta 07 - "
        "Feature Engineering ve PCA"
    )


# ==========================================
# 12. STREAMLIT ANA EKRAN
# ==========================================

def render(df):

    st.title(
        "Hafta 06 - Korelasyon ve Kovaryans Analizi"
    )

    st.markdown('**Amaç:** Değişkenlerin birlikte değişimini ve ilişkilerini ölçmek.\n\n**Neden gerekli?** Tekrarlayan bilgi ve hedefle ilişkili özellikler hakkında fikir edinmek gerekir.\n\n**Titanic uygulaması:** Eğitim kümesinde Pearson, Spearman, Kendall, kovaryans ve kategorik ilişki ölçüleri incelenir.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('Düşük korelasyon tek başına sütun silme gerekçesi değildir; seçim CV sonuçlarıyla değerlendirilir.')
    st.caption('Düşük korelasyon tek başına sütun silme gerekçesi değildir; seçim CV sonuçlarıyla değerlendirilir.')

    train_df, test_df = split_data(df)

    correlation_df = train_df.copy()

    correlation_df["FamilySize"] = (
        correlation_df["SibSp"]
        + correlation_df["Parch"]
        + 1
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Toplam Veri",
        len(df)
    )

    c2.metric(
        "Analiz Edilen Eğitim Verisi",
        len(correlation_df)
    )

    c3.metric(
        "Ayrılan Test Verisi",
        len(test_df)
    )

    st.info(
        "Korelasyon analizleri yalnızca eğitim "
        "alt kümesi üzerinde gerçekleştirilir. "
        "Test verisine müdahale edilmez."
    )

    sections = {
        "Kovaryans": render_covariance,
        "Kovaryans Matrisi": render_covariance_matrix,
        "Pearson / Spearman / Kendall":
            render_correlation_methods,
        "Korelasyon Matrisi":
            render_correlation_matrix,
        "Point-Biserial":
            render_point_biserial,
        "Chi-Square / Cramér's V":
            render_categorical_relationship,
        "Multicollinearity / VIF":
            render_multicollinearity,
        "Korelasyon Laboratuvarı": None,
        "Matematik Laboratuvarı": None,
        "Haftalık Özet": None
    }

    selected = st.radio(
        "Analiz Bölümü",
        list(sections.keys()),
        horizontal=True,
        key="week06_section"
    )

    st.divider()

    if selected == "Korelasyon Laboratuvarı":

        render_correlation_lab()

    elif selected == "Matematik Laboratuvarı":

        render_math_lab()

    elif selected == "Haftalık Özet":

        render_summary()

    else:

        sections[selected](correlation_df)
