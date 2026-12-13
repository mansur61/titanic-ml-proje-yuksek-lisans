
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    MinMaxScaler,
    StandardScaler,
    RobustScaler,
    MaxAbsScaler,
    PowerTransformer
)

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

from src.week02_statistics import calculate_statistics


# ==========================================
# 1. TRAIN / TEST AYRIMI
# ==========================================

def split_data(df):

    train, test = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["Survived"]
    )

    return train.copy(), test.copy()


# ==========================================
# 2. EKSIK DEGERLERI DOLDUR
# ==========================================

def prepare_column(train, test, column):

    imputer = SimpleImputer(
        strategy="median"
    )

    train_values = imputer.fit_transform(
        train[[column]]
    )

    test_values = imputer.transform(
        test[[column]]
    )

    return (
        pd.Series(
            train_values.ravel(),
            index=train.index,
            name=column
        ),
        pd.Series(
            test_values.ravel(),
            index=test.index,
            name=column
        )
    )


# ==========================================
# 3. SCALER OLUSTUR
# ==========================================

def create_scaler(method):

    scalers = {
        "Min-Max": MinMaxScaler(
            feature_range=(0, 1)
        ),
        "Standard": StandardScaler(),
        "Robust": RobustScaler(
            quantile_range=(25, 75)
        ),
        "MaxAbs": MaxAbsScaler()
    }

    return scalers[method]


# ==========================================
# 4. SCALING
# ==========================================

def apply_scaling(train, test, method):

    scaler = create_scaler(method)

    train_scaled = scaler.fit_transform(
        train.to_frame()
    ).ravel()

    test_scaled = scaler.transform(
        test.to_frame()
    ).ravel()

    return (
        pd.Series(
            train_scaled,
            index=train.index
        ),
        pd.Series(
            test_scaled,
            index=test.index
        ),
        scaler
    )


# ==========================================
# 5. DAGILIM DONUSUMLERI
# ==========================================

def apply_distribution_transform(
    train,
    test,
    method
):

    transformer = None

    if method == "Log1p":

        train_result = np.log1p(train)
        test_result = np.log1p(test)

    elif method == "Square Root":

        train_result = np.sqrt(train)
        test_result = np.sqrt(test)

    elif method == "Box-Cox":

        transformer = PowerTransformer(
            method="box-cox",
            standardize=False
        )

        train_result = transformer.fit_transform(
            train.to_frame() + 1
        ).ravel()

        test_result = transformer.transform(
            test.to_frame() + 1
        ).ravel()

    elif method == "Yeo-Johnson":

        transformer = PowerTransformer(
            method="yeo-johnson",
            standardize=False
        )

        train_result = transformer.fit_transform(
            train.to_frame()
        ).ravel()

        test_result = transformer.transform(
            test.to_frame()
        ).ravel()

    else:

        train_result = train.copy()
        test_result = test.copy()

    return (
        pd.Series(
            train_result,
            index=train.index
        ),
        pd.Series(
            test_result,
            index=test.index
        ),
        transformer
    )


# ==========================================
# 6. ISTATISTIKSEL KARSILASTIRMA
# ==========================================

def compare_statistics(before, after):

    before_stats = calculate_statistics(before)
    after_stats = calculate_statistics(after)

    keys = [
        "Mean",
        "Median",
        "Variance",
        "Std",
        "Min",
        "Max",
        "Range",
        "IQR"
    ]

    result = pd.DataFrame({
        "İstatistik": keys,
        "Önce": [
            before_stats[key] for key in keys
        ],
        "Sonra": [
            after_stats[key] for key in keys
        ]
    })

    extra = pd.DataFrame({
        "İstatistik": [
            "Population Std",
            "Skewness",
            "Kurtosis"
        ],
        "Önce": [
            before.std(ddof=0),
            before.skew(),
            before.kurt()
        ],
        "Sonra": [
            after.std(ddof=0),
            after.skew(),
            after.kurt()
        ]
    })

    return pd.concat(
        [result, extra],
        ignore_index=True
    )


# ==========================================
# 7. GRAFIK KARSILASTIRMA
# ==========================================

def plot_comparison(before, after, method):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 7)
    )

    sns.histplot(
        before,
        bins=25,
        kde=True,
        ax=axes[0, 0],
        color="steelblue"
    )

    axes[0, 0].set_title(
        "Orijinal Dağılım"
    )

    sns.histplot(
        after,
        bins=25,
        kde=True,
        ax=axes[0, 1],
        color="seagreen"
    )

    axes[0, 1].set_title(
        f"{method} Sonrası"
    )

    sns.boxplot(
        x=before,
        ax=axes[1, 0],
        color="steelblue"
    )

    axes[1, 0].set_title(
        "Orijinal Box Plot"
    )

    sns.boxplot(
        x=after,
        ax=axes[1, 1],
        color="seagreen"
    )

    axes[1, 1].set_title(
        "Dönüştürülmüş Box Plot"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==========================================
# 8. BINNING
# ==========================================

def apply_binning(train, test, method, bins=4):

    if method == "Domain Based":

        edges = [
            0, 18, 35, 60, np.inf
        ]

        labels = [
            "Child",
            "Young",
            "Adult",
            "Senior"
        ]

        train_result = pd.cut(
            train,
            bins=edges,
            labels=labels,
            right=False
        )

        test_result = pd.cut(
            test,
            bins=edges,
            labels=labels,
            right=False
        )

    else:

        if method == "Equal Width":

            _, edges = pd.cut(
                train,
                bins=bins,
                retbins=True,
                duplicates="drop"
            )

        else:

            _, edges = pd.qcut(
                train,
                q=bins,
                retbins=True,
                duplicates="drop"
            )

        # Test verisinde eğitim min/max
        # dışındaki değerleri de kapsa.
        edges = edges.copy()

        edges[0] = -np.inf
        edges[-1] = np.inf

        train_result = pd.cut(
            train,
            bins=edges,
            include_lowest=True
        )

        test_result = pd.cut(
            test,
            bins=edges,
            include_lowest=True
        )

    return train_result, test_result


# ==========================================
# 9. STREAMLIT EKRANI
# ==========================================

def render(df):

    st.title("Hafta 04 - Veri Dönüşümleri")
    st.caption('Ders akışındaki yeri: Dönüşüm ve ölçekleme adaylarını öğreniyoruz; nihai tercih performans deneylerine bağlıdır.')

    st.markdown('**Amaç:** Ölçekleme ve dağılım dönüşümlerini karşılaştırmak.\n\n**Neden gerekli?** Age ve Fare farklı ölçeklerdedir; mesafe ve gradyan temelli yöntemler bundan etkilenebilir. Çarpıklık dönüşümü ise ayrı bir işlemdir.\n\n**Titanic uygulaması:** %80 eğitim / %20 bağımsız test ayrılır; imputer ve dönüşüm parametreleri yalnızca eğitimden öğrenilir.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('StandardScaler, LR, SVM ve KNN gibi modellerde yararlı olabilir; ağaçlarda genellikle gerekli değildir. Log ve Box-Cox dahil yöntemlerin katkısını sonraki deneylerde ölçeceğiz.')
    st.caption('StandardScaler, LR, SVM ve KNN gibi modellerde yararlı olabilir; ağaçlarda genellikle gerekli değildir. Log ve Box-Cox dahil yöntemlerin katkısını sonraki deneylerde ölçeceğiz.')

    st.write("""
    Sayısal değişkenlerin ölçeğini ve
    dağılımını değiştirerek yöntemleri
    Titanic üzerinde karşılaştırıyoruz.
    """)

    train_df, test_df = split_data(df)

    c1, c2, c3 = st.columns(3)

    c1.metric("Toplam Gözlem", len(df))

    c2.metric("Eğitim Verisi", len(train_df))

    c3.metric("Yerel Test Verisi", len(test_df))

    st.info("""
    Dönüşüm parametreleri yalnızca eğitim
    verisinden öğrenilir. Yerel test verisine
    aynı parametreler uygulanır.
    """)

    tabs = st.tabs([
        "Scaling",
        "Dağılım Dönüşümleri",
        "Binning",
        "Elle Hesaplama",
        "Fit ve Transform",
        "Haftalık Özet"
    ])


    # --------------------------------------
    # TAB 1 - SCALING
    # --------------------------------------

    with tabs[0]:

        st.header("Ölçeklendirme Yöntemleri")

        column = st.selectbox(
            "Sayısal değişken",
            ["Age", "Fare", "SibSp", "Parch"],
            key="scaling_column"
        )

        method = st.radio(
            "Scaling yöntemi",
            [
                "Min-Max",
                "Standard",
                "Robust",
                "MaxAbs"
            ],
            horizontal=True
        )

        train, test = prepare_column(
            train_df,
            test_df,
            column
        )

        train_scaled, test_scaled, scaler = (
            apply_scaling(
                train,
                test,
                method
            )
        )

        formulas = {
            "Min-Max":
                r"x'=\frac{x-x_{min}}"
                r"{x_{max}-x_{min}}",

            "Standard":
                r"z=\frac{x-\mu}{\sigma}",

            "Robust":
                r"x'=\frac{x-Median}{Q_3-Q_1}",

            "MaxAbs":
                r"x'=\frac{x}{\max(|X|)}"
        }

        st.latex(formulas[method])

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Minimum",
            f"{train_scaled.min():.4f}"
        )

        c2.metric(
            "Maksimum",
            f"{train_scaled.max():.4f}"
        )

        c3.metric(
            "Ortalama",
            f"{train_scaled.mean():.4f}"
        )

        st.subheader("Önce ve Sonra")

        comparison = pd.DataFrame({
            "Orijinal": train,
            "Dönüştürülmüş": train_scaled
        })

        st.dataframe(
            comparison.head(20).round(4)
        )

        plot_comparison(
            train,
            train_scaled,
            method
        )

        st.subheader("İstatistiksel Karşılaştırma")

        st.dataframe(
            compare_statistics(
                train,
                train_scaled
            ).round(4),
            hide_index=True
        )

        st.subheader("Tüm Scaler Yöntemleri")

        all_results = pd.DataFrame({
            "Orijinal": train
        })

        for scaler_name in [
            "Min-Max",
            "Standard",
            "Robust",
            "MaxAbs"
        ]:

            result, _, _ = apply_scaling(
                train,
                test,
                scaler_name
            )

            all_results[scaler_name] = result

        st.dataframe(
            all_results.head(20).round(4)
        )

        st.dataframe(
            all_results.describe().round(4)
        )


    # --------------------------------------
    # TAB 2 - DAGILIM DONUSUMLERI
    # --------------------------------------

    with tabs[1]:

        st.header("Dağılım Dönüşümleri")

        column = st.selectbox(
            "Dönüştürülecek değişken",
            ["Fare", "Age"],
            key="distribution_column"
        )

        method = st.radio(
            "Dönüşüm yöntemi",
            [
                "Original",
                "Log1p",
                "Square Root",
                "Box-Cox",
                "Yeo-Johnson"
            ],
            horizontal=True
        )

        train, test = prepare_column(
            train_df,
            test_df,
            column
        )

        transformed, transformed_test, transformer = (
            apply_distribution_transform(
                train,
                test,
                method
            )
        )

        if method == "Log1p":

            st.latex(r"x'=\ln(1+x)")

        elif method == "Square Root":

            st.latex(r"x'=\sqrt{x}")

        elif method == "Box-Cox":

            st.latex(
                r"T_\lambda(x)="
                r"\frac{x^\lambda-1}{\lambda}"
            )

            st.caption(
                "Lambda sıfırsa ln(x) kullanılır. "
                "Fare için x+1 uygulanmaktadır."
            )

        elif method == "Yeo-Johnson":

            st.write("""
            Pozitif, sıfır ve negatif değerlerde
            çalışabilen kuvvet dönüşümü.
            """)

        if transformer is not None:

            st.metric(
                "Öğrenilen Lambda",
                f"{transformer.lambdas_[0]:.4f}"
            )

        c1, c2 = st.columns(2)

        c1.metric(
            "Skewness - Önce",
            f"{train.skew():.4f}"
        )

        c2.metric(
            "Skewness - Sonra",
            f"{transformed.skew():.4f}"
        )

        plot_comparison(
            train,
            transformed,
            method
        )

        st.dataframe(
            compare_statistics(
                train,
                transformed
            ).round(4),
            hide_index=True
        )

        st.subheader("Tüm Yöntemleri Karşılaştır")

        results = []

        for name in [
            "Original",
            "Log1p",
            "Square Root",
            "Box-Cox",
            "Yeo-Johnson"
        ]:

            values, _, fitted = (
                apply_distribution_transform(
                    train,
                    test,
                    name
                )
            )

            results.append({
                "Yöntem": name,
                "Mean": values.mean(),
                "Std": values.std(),
                "Skewness": values.skew(),
                "Kurtosis": values.kurt(),
                "Lambda": (
                    fitted.lambdas_[0]
                    if fitted is not None
                    else np.nan
                )
            })

        st.dataframe(
            pd.DataFrame(results).round(4),
            hide_index=True
        )

        st.info("""
        Skewness sıfıra yaklaştığında dağılımın
        çarpıklığı azalabilir.

        Ancak bu durum tek başına normal
        dağılımı veya daha başarılı bir modeli
        garanti etmez.
        """)


    # --------------------------------------
    # TAB 3 - BINNING
    # --------------------------------------

    with tabs[2]:

        st.header("Binning / Discretization")
        st.caption('Sürekli değerleri aralıklara ayırır; ayrıntı kaybı olabilir.')

        train, test = prepare_column(
            train_df,
            test_df,
            "Age"
        )

        method = st.radio(
            "Binning yöntemi",
            [
                "Domain Based",
                "Equal Width",
                "Equal Frequency"
            ],
            horizontal=True
        )

        bins = 4

        if method != "Domain Based":

            bins = st.slider(
                "Grup sayısı",
                min_value=2,
                max_value=10,
                value=4
            )

        train_groups, test_groups = (
            apply_binning(
                train,
                test,
                method,
                bins
            )
        )

        preview = pd.DataFrame({
            "Age": train,
            "AgeGroup": train_groups
        })

        st.dataframe(
            preview.head(20)
        )

        counts = (
            train_groups.value_counts()
            .sort_index()
        )

        counts.index = counts.index.astype(str)

        st.subheader("Gruplardaki Yolcu Sayıları")

        st.bar_chart(counts)

        st.dataframe(
            counts.to_frame("Gözlem Sayısı")
        )

        st.write(
            "Oluşan grup sayısı:",
            len(train_groups.cat.categories)
        )

        st.caption("""
        Tekrarlanan quantile sınırları nedeniyle
        Equal Frequency yönteminde istenenden
        daha az grup oluşabilir.
        """)

        st.warning("""
        Binning bilgi kaybına neden olabilir.
        Orijinal Age sütununu koruyoruz.
        """)


    # --------------------------------------
    # TAB 4 - ELLE HESAPLAMA
    # --------------------------------------

    with tabs[3]:

        st.header("Matematik Laboratuvarı")

        initial_values = [
            22, 38, 26, 35, 35
        ]

        values = []

        for i, value in enumerate(initial_values):

            entered = st.number_input(
                f"X{i + 1}",
                value=float(value),
                min_value=0.0,
                key=f"week04_sample_{i}"
            )

            values.append(entered)

        sample = pd.Series(
            values,
            name="Age"
        )

        minimum = sample.min()
        maximum = sample.max()
        mean = sample.mean()
        std = sample.std(ddof=0)

        median = sample.median()

        q1 = sample.quantile(0.25)
        q3 = sample.quantile(0.75)

        iqr = q3 - q1

        st.dataframe(
            pd.DataFrame({
                "İstatistik": [
                    "Minimum",
                    "Maximum",
                    "Mean",
                    "Population Std",
                    "Median",
                    "Q1",
                    "Q3",
                    "IQR"
                ],
                "Değer": [
                    minimum,
                    maximum,
                    mean,
                    std,
                    median,
                    q1,
                    q3,
                    iqr
                ]
            }).round(4),
            hide_index=True
        )

        result = pd.DataFrame({
            "Orijinal": sample
        })

        for method in [
            "Min-Max",
            "Standard",
            "Robust",
            "MaxAbs"
        ]:

            scaler = create_scaler(method)

            result[method] = (
                scaler.fit_transform(
                    sample.to_frame()
                ).ravel()
            )

        result["Log1p"] = np.log1p(sample)
        result["Square Root"] = np.sqrt(sample)

        st.subheader("Hesaplama Sonuçları")

        st.dataframe(result.round(4))

        x = sample.iloc[0]

        st.subheader("İlk Gözlem İçin Min-Max")

        if maximum != minimum:

            st.latex(
                rf"x'=\frac{{{x:.2f}-{minimum:.2f}}}"
                rf"{{{maximum:.2f}-{minimum:.2f}}}"
                rf"={result['Min-Max'].iloc[0]:.4f}"
            )

        else:

            st.write(
                "Sabit sütun: MinMaxScaler "
                "sıfır aralığını özel olarak yönetir."
            )

        st.subheader("İlk Gözlem İçin Standardization")

        if std != 0:

            st.latex(
                rf"z=\frac{{{x:.2f}-{mean:.2f}}}"
                rf"{{{std:.4f}}}"
                rf"={result['Standard'].iloc[0]:.4f}"
            )

        else:

            st.write(
                "Sabit sütun: standart sapma sıfır."
            )

        st.subheader("İlk Gözlem İçin Robust Scaling")
        st.caption('Ölçekleme değerlerin birimini değiştirir; sınıf etiketi üretmez.')

        if iqr != 0:

            st.latex(
                rf"x'=\frac{{{x:.2f}-{median:.2f}}}"
                rf"{{{iqr:.4f}}}"
                rf"={result['Robust'].iloc[0]:.4f}"
            )

        else:

            st.write(
                "IQR sıfır: RobustScaler "
                "bu durumu özel olarak yönetir."
            )

        st.subheader("İlk Gözlem İçin Log Transform")

        st.latex(
            rf"x'=\ln(1+{x:.2f})"
            rf"={np.log1p(x):.4f}"
        )

        st.caption("""
        Buradaki değerleri değiştirmek
        orijinal Titanic verisini etkilemez.
        """)


    # --------------------------------------
    # TAB 5 - FIT VE TRANSFORM
    # --------------------------------------

    with tabs[4]:

        st.header("Data Leakage Deneyi")

        st.write("""
        Eğitim verisinden öğrendiğimiz
        minimum ve maksimum değerleri
        yeni gözlemlere uygulayacağız.
        """)

        example_train = pd.DataFrame({
            "Age": [22, 26, 35, 38]
        })

        new_age = st.number_input(
            "Yeni yolcunun yaşı",
            min_value=0.0,
            value=54.0
        )

        example_test = pd.DataFrame({
            "Age": [new_age]
        })

        scaler = MinMaxScaler()

        scaled_train = scaler.fit_transform(
            example_train
        )

        scaled_test = scaler.transform(
            example_test
        )

        st.write("Eğitim verisi")

        st.dataframe(
            example_train.assign(
                Scaled=scaled_train.ravel()
            )
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Öğrenilen Minimum",
            scaler.data_min_[0]
        )

        c2.metric(
            "Öğrenilen Maksimum",
            scaler.data_max_[0]
        )

        st.latex(
            rf"x'=\frac{{{new_age}-22}}{{38-22}}"
            rf"={scaled_test[0, 0]:.4f}"
        )

        st.metric(
            "Yeni Yolcu - Scaled",
            f"{scaled_test[0, 0]:.4f}"
        )

        if not 0 <= scaled_test[0, 0] <= 1:

            st.warning("""
            Yeni gözlem eğitim aralığının dışında.
            Min-Max sonucu 0-1 dışında olabilir.
            """)

        st.subheader("Doğru Kullanım")

        st.code("""
scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)
        """, language="python")

        st.subheader("Yanlış Kullanım")

        st.code("""
X_test = scaler.fit_transform(X_test)
        """, language="python")

        st.error("""
        Test verisinde yeniden fit yapılırsa
        eğitimde öğrenilen ölçek kaybolur.
        """)


    # --------------------------------------
    # TAB 6 - HAFTALIK OZET
    # --------------------------------------

    with tabs[5]:

        st.header("Haftalık Özet")

        summary = pd.DataFrame({
            "Yöntem": [
                "Min-Max",
                "StandardScaler",
                "RobustScaler",
                "MaxAbsScaler",
                "Log1p",
                "Square Root",
                "Box-Cox",
                "Yeo-Johnson",
                "Equal Width",
                "Equal Frequency",
                "Domain Based Binning"
            ],
            "Amaç": [
                "Belirli aralığa ölçekleme",
                "Ortalama 0, std 1",
                "Median ve IQR ile ölçekleme",
                "Maksimum mutlak değerle ölçekleme",
                "Büyük değerleri sıkıştırma",
                "Karekök dönüşümü",
                "Pozitif veride kuvvet dönüşümü",
                "Genel kuvvet dönüşümü",
                "Eşit genişlikli gruplar",
                "Yaklaşık eşit frekanslı gruplar",
                "Alan bilgisine göre gruplama"
            ]
        })

        st.dataframe(
            summary,
            hide_index=True
        )

        st.success("""
        Veri dönüşümlerini Titanic üzerinde
        karşılaştırdık.

        Henüz model eğitmedik. Dönüşüm
        yöntemlerinin nihai seçimini model
        doğrulama sonuçlarına göre yapacağız.
        """)
