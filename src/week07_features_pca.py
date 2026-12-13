
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler
)

from sklearn.impute import SimpleImputer

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    chi2,
    f_classif,
    mutual_info_classif,
    RFE,
    SelectFromModel
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA

from src.week04_transformations import split_data


RANDOM_STATE = 42


# ==========================================
# 1. GRAFIK YARDIMCI FONKSIYONU
# ==========================================

def show_figure(fig):

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

def create_features(df):

    result = df.copy()

    # Aile büyüklüğü
    result["FamilySize"] = (
        result["SibSp"]
        + result["Parch"]
        + 1
    )

    # Yolcu yalnız mı?
    result["IsAlone"] = (
        result["FamilySize"] == 1
    ).astype(int)

    # İsim içerisinden unvan çıkarma
    result["Title"] = (
        result["Name"]
        .str.extract(
            r",\s*([^.]*)\.",
            expand=False
        )
        .str.strip()
        .fillna("Unknown")
    )

    # Benzer unvanları birleştirme
    result["Title"] = result["Title"].replace({
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs"
    })

    common_titles = [
        "Mr",
        "Mrs",
        "Miss",
        "Master",
        "Unknown"
    ]

    result["Title"] = result["Title"].where(
        result["Title"].isin(common_titles),
        "Rare"
    )

    # Kabin bilgisi mevcut mu?
    result["HasCabin"] = (
        result["Cabin"].notna()
    ).astype(int)

    # Kabinin ilk karakterinden güverte bilgisi
    result["Deck"] = (
        result["Cabin"]
        .str[0]
        .fillna("Unknown")
    )

    # Aile büyüklüğüne göre ücret göstergesi
    result["FarePerPerson"] = (
        result["Fare"]
        / result["FamilySize"]
    )

    # Logaritmik ücret dönüşümü
    result["LogFare"] = np.log1p(
        result["Fare"]
    )

    # Çocuk yolcu
    result["IsChild"] = np.where(
        result["Age"].isna(),
        np.nan,
        (result["Age"] < 16).astype(int)
    )

    # Yaş grupları
    result["AgeGroup"] = pd.cut(
        result["Age"],
        bins=[0, 12, 18, 35, 60, np.inf],
        labels=[
            "Child",
            "Teenager",
            "YoungAdult",
            "Adult",
            "Senior"
        ],
        include_lowest=True
    )

    # Aile büyüklüğü kategorisi
    result["FamilyGroup"] = pd.cut(
        result["FamilySize"],
        bins=[0, 1, 4, np.inf],
        labels=[
            "Alone",
            "SmallFamily",
            "LargeFamily"
        ]
    )

    return result


# ==========================================
# 3. FEATURE ENGINEERING EKRANI
# ==========================================

def render_feature_engineering(df):

    st.header("Feature Engineering")
    st.caption('Mevcut bilgilerden yeni model girdileri üretir.')

    engineered = create_features(df)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Orijinal Sütun",
        df.shape[1]
    )

    c2.metric(
        "Yeni Sütun Sayısı",
        engineered.shape[1]
    )

    c3.metric(
        "Eklenen Özellik",
        engineered.shape[1] - df.shape[1]
    )

    st.subheader("Orijinal Veri")

    st.dataframe(df.head(15))

    st.subheader("Oluşturulan Özellikler")

    new_columns = [
        column
        for column in engineered.columns
        if column not in df.columns
    ]

    st.dataframe(
        engineered[
            ["PassengerId"] + new_columns
        ].head(30)
    )

    st.subheader("FamilySize")

    st.latex(
        r"FamilySize=SibSp+Parch+1"
    )

    st.dataframe(
        engineered[
            [
                "SibSp",
                "Parch",
                "FamilySize",
                "IsAlone"
            ]
        ].head(15)
    )

    st.subheader("FarePerPerson")

    st.latex(
        r"FarePerPerson="
        r"\frac{Fare}{FamilySize}"
    )

    st.dataframe(
        engineered[
            [
                "Fare",
                "FamilySize",
                "FarePerPerson"
            ]
        ].head(15).round(4)
    )

    st.caption(
        "FarePerPerson yaklaşık bir ücret göstergesidir. "
        "Aile üyelerinin aynı bileti paylaştığını "
        "garanti etmez."
    )

    st.subheader("Title Extraction")

    st.dataframe(
        engineered[
            ["Name", "Title"]
        ].head(20)
    )

    st.subheader("Cabin ve Deck")

    st.dataframe(
        engineered[
            ["Cabin", "HasCabin", "Deck"]
        ].head(20)
    )

    st.subheader("Yaş Grupları")

    st.dataframe(
        engineered[
            ["Age", "AgeGroup", "IsChild"]
        ].head(20)
    )

    st.subheader(
        "Yeni Özelliklerin Hayatta Kalma İlişkisi"
    )

    selected = st.selectbox(
        "Yeni özellik",
        [
            "FamilySize",
            "IsAlone",
            "Title",
            "HasCabin",
            "Deck",
            "AgeGroup",
            "FamilyGroup",
            "IsChild"
        ]
    )

    summary = (
        engineered.groupby(
            selected,
            observed=True
        )["Survived"]
        .agg(["count", "sum", "mean"])
    )

    summary.columns = [
        "Yolcu Sayısı",
        "Hayatta Kalan",
        "Hayatta Kalma Oranı"
    ]

    summary["Hayatta Kalma Oranı"] *= 100

    st.dataframe(summary.round(4))

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=engineered,
        x=selected,
        y="Survived",
        errorbar=None,
        ax=ax
    )

    ax.set_ylabel("Hayatta Kalma Oranı")
    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=30
    )

    show_figure(fig)

    st.download_button(
        "Feature Engineering CSV İndir",
        data=engineered.to_csv(index=False),
        file_name="titanic_week07_features.csv",
        mime="text/csv"
    )

    st.caption(
        "Bu çıktı eğitim alt kümesine ait "
        "keşif amaçlı bir dosyadır."
    )


# ==========================================
# 4. FEATURE SELECTION ICIN VERI HAZIRLAMA
# ==========================================

def prepare_features(df, use_engineered=True):

    data = create_features(df)

    numeric_columns = [
        "Age",
        "Fare",
        "SibSp",
        "Parch"
    ]

    categorical_columns = [
        "Sex",
        "Pclass",
        "Embarked"
    ]

    if use_engineered:

        numeric_columns += [
            "FamilySize",
            "IsAlone",
            "HasCabin",
            "FarePerPerson",
            "LogFare",
            "IsChild"
        ]

        categorical_columns += [
            "Title",
            "Deck",
            "AgeGroup",
            "FamilyGroup"
        ]

    # Sayısal eksik değerler
    numeric_imputer = SimpleImputer(
        strategy="median"
    )

    numeric_data = pd.DataFrame(
        numeric_imputer.fit_transform(
            data[numeric_columns]
        ),
        columns=numeric_columns,
        index=data.index
    )

    # Kategorik eksik değerler
    categorical_data = (
        data[categorical_columns]
        .astype("string")
        .fillna("Unknown")
    )

    # One-Hot Encoding
    categorical_data = pd.get_dummies(
        categorical_data,
        drop_first=True,
        dtype=int
    )

    # Feature matrisi
    X = pd.concat(
        [
            numeric_data,
            categorical_data
        ],
        axis=1
    )

    # Target
    y = data["Survived"].astype(int)

    return X, y


# ==========================================
# 5. VARIANCE THRESHOLD
# ==========================================

def render_variance_threshold(X):

    st.header("Variance Threshold")

    st.latex(
        r"\sigma^2="
        r"\frac{1}{n}"
        r"\sum_{i=1}^{n}(x_i-\mu)^2"
    )

    scale = st.checkbox(
        "Önce MinMaxScaler uygula",
        value=True,
        key="variance_scale"
    )

    if scale:

        data = pd.DataFrame(
            MinMaxScaler().fit_transform(X),
            columns=X.columns,
            index=X.index
        )

    else:

        data = X.copy()

    threshold = st.slider(
        "Varyans eşik değeri",
        min_value=0.0,
        max_value=0.25,
        value=0.01,
        step=0.005
    )

    variances = data.var(ddof=0)

    selector = VarianceThreshold(
        threshold=threshold
    )

    try:

        selector.fit(data)

        support = selector.get_support()

    except ValueError:

        support = np.zeros(
            len(data.columns),
            dtype=bool
        )

    result = pd.DataFrame({
        "Feature": data.columns,
        "Variance": variances.to_numpy(),
        "Selected": support
    })

    result = result.sort_values(
        "Variance",
        ascending=False
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Toplam Özellik",
        len(result)
    )

    c2.metric(
        "Seçilen",
        int(support.sum())
    )

    c3.metric(
        "Elenen",
        int((~support).sum())
    )

    st.dataframe(
        result.round(6),
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.barplot(
        data=result,
        x="Variance",
        y="Feature",
        hue="Selected",
        dodge=False,
        ax=ax
    )

    ax.axvline(
        threshold,
        color="red",
        linestyle="--",
        label="Threshold"
    )

    ax.legend()

    show_figure(fig)

    st.warning(
        "Düşük varyans, özelliğin tahmin "
        "açısından gereksiz olduğunu garanti etmez."
    )

    st.caption(
        "StandardScaler sonrasında sabit olmayan "
        "özelliklerin varyansı yaklaşık 1 olacağından "
        "Variance Threshold ayırt ediciliğini kaybedebilir."
    )


# ==========================================
# 6. FILTER METHODS
# ==========================================

def render_filter_methods(X, y):

    st.header("Filter Methods")

    method = st.radio(
        "Özellik seçim yöntemi",
        [
            "Chi-Square",
            "ANOVA F-Test",
            "Mutual Information"
        ],
        horizontal=True
    )

    k = st.slider(
        "Seçilecek özellik sayısı",
        1,
        X.shape[1],
        min(10, X.shape[1]),
        key="filter_k"
    )

    if method == "Chi-Square":

        # Chi-Square için kategorik / ikili
        # özellikleri kullanıyoruz.
        discrete_columns = [
            col for col in X.columns
            if X[col].isin([0, 1]).all()
        ]

        data = X[discrete_columns].copy()

        if data.empty:

            st.warning(
                "Uygun kategorik özellik bulunamadı."
            )

            return

        k = min(k, data.shape[1])

        selector = SelectKBest(
            score_func=chi2,
            k=k
        )

        st.latex(
            r"\chi^2="
            r"\sum\frac{(O-E)^2}{E}"
        )

        st.caption(
            "Chi-Square için negatif olmayan "
            "ikili gösterge özellikleri kullanıldı."
        )

    elif method == "ANOVA F-Test":

        data = X.copy()

        selector = SelectKBest(
            score_func=f_classif,
            k=k
        )

        st.latex(
            r"F=\frac{MS_{between}}{MS_{within}}"
        )

    else:

        data = X.copy()

        discrete_mask = np.array([
            (
                data[col].isin([0, 1]).all()
                or col in [
                    "SibSp",
                    "Parch",
                    "FamilySize"
                ]
            )
            for col in data.columns
        ])

        def mi_score(features, target):

            return mutual_info_classif(
                features,
                target,
                discrete_features=discrete_mask,
                random_state=RANDOM_STATE
            )

        selector = SelectKBest(
            score_func=mi_score,
            k=k
        )

        st.latex(
            r"I(X;Y)="
            r"\sum_{x,y}p(x,y)"
            r"\log\frac{p(x,y)}{p(x)p(y)}"
        )

        st.caption(
            "Formül ayrık değişkenler içindir. "
            "Scikit-learn sürekli değişkenlerde "
            "komşuluk tabanlı tahmin kullanır."
        )

    selector.fit(data, y)

    result = pd.DataFrame({
        "Feature": data.columns,
        "Score": selector.scores_,
        "Selected": selector.get_support()
    })

    if hasattr(selector, "pvalues_"):

        if selector.pvalues_ is not None:

            result["P-Value"] = selector.pvalues_

    result = result.sort_values(
        "Score",
        ascending=False
    )

    st.dataframe(
        result.round(6),
        hide_index=True
    )

    st.subheader("Feature Scores")

    fig, ax = plt.subplots(figsize=(10, 7))

    plot_data = (
        result.replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna(subset=["Score"])
        .head(20)
    )

    sns.barplot(
        data=plot_data,
        x="Score",
        y="Feature",
        hue="Selected",
        dodge=False,
        ax=ax
    )

    show_figure(fig)

    selected_features = result.loc[
        result["Selected"],
        "Feature"
    ].tolist()

    st.subheader("Seçilen Özellikler")

    st.write(selected_features)

    st.caption(
        "Farklı seçim yöntemlerinin skorları "
        "doğrudan birbirleriyle karşılaştırılmaz."
    )


# ==========================================
# 7. WRAPPER METHOD - RFE
# ==========================================

def render_wrapper_methods(X, y):

    st.header(
        "Wrapper Method - Recursive Feature Elimination"
    )

    k = st.slider(
        "Seçilecek özellik sayısı",
        1,
        X.shape[1],
        min(10, X.shape[1]),
        key="rfe_k"
    )

    estimator_type = st.radio(
        "Temel model",
        [
            "Logistic Regression",
            "Random Forest"
        ],
        horizontal=True
    )

    if estimator_type == "Logistic Regression":

        scaler = StandardScaler()

        data = scaler.fit_transform(X)

        estimator = LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        )

    else:

        data = X

        estimator = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    selector = RFE(
        estimator=estimator,
        n_features_to_select=k,
        step=1
    )

    if st.button(
        "RFE Hesapla",
        key="run_rfe"
    ):

        with st.spinner(
            "Özellikler sırayla değerlendiriliyor..."
        ):

            selector.fit(data, y)

        result = pd.DataFrame({
            "Feature": X.columns,
            "Ranking": selector.ranking_,
            "Selected": selector.support_
        })

        result = result.sort_values(
            "Ranking"
        )

        st.dataframe(
            result,
            hide_index=True
        )

        st.subheader("Seçilen Özellikler")

        st.write(
            result.loc[
                result["Selected"],
                "Feature"
            ].tolist()
        )

        fig, ax = plt.subplots(
            figsize=(10, 8)
        )

        sns.barplot(
            data=result,
            x="Ranking",
            y="Feature",
            hue="Selected",
            dodge=False,
            ax=ax
        )

        show_figure(fig)

        st.success(
            "RFE işlemi tamamlandı."
        )

    st.caption(
        "Ranking = 1 olan özellikler seçilmiştir. "
        "RFE sırasında modeller özellik seçimi "
        "amacıyla eğitilir."
    )


# ==========================================
# 8. EMBEDDED METHODS
# ==========================================

def render_embedded_methods(X, y):

    st.header("Embedded Methods")

    method = st.radio(
        "Özellik önem yöntemi",
        [
            "L1 Logistic Regression",
            "Random Forest"
        ],
        horizontal=True
    )

    if method == "L1 Logistic Regression":

        c_value = st.select_slider(
            "C - Regularization parametresi",
            options=[
                0.001,
                0.01,
                0.1,
                1.0,
                10.0,
                100.0
            ],
            value=0.1
        )

        scaler = StandardScaler()

        data = scaler.fit_transform(X)

        model = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=c_value,
            max_iter=2000,
            random_state=RANDOM_STATE
        )

        model.fit(data, y)

        coefficients = model.coef_[0]

        importance = np.abs(coefficients)

        selected = importance > 1e-8

        result = pd.DataFrame({
            "Feature": X.columns,
            "Coefficient": coefficients,
            "Importance": importance,
            "Selected": selected
        })

        st.latex(
            r"L_{total}=L+\lambda\sum_j|w_j|"
        )

        st.caption(
            "C küçüldükçe regularization güçlenir. "
            "Bazı katsayılar sıfıra yaklaşabilir "
            "veya tamamen sıfırlanabilir."
        )

    else:

        tree_count = st.slider(
            "Ağaç sayısı",
            50,
            300,
            100,
            step=50
        )

        model = RandomForestClassifier(
            n_estimators=tree_count,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        model.fit(X, y)

        importance = model.feature_importances_

        selector = SelectFromModel(
            model,
            threshold="mean",
            prefit=True
        )

        selected = selector.get_support()

        result = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importance,
            "Selected": selected
        })

        st.caption(
            "Ortalama önem skorunun üzerindeki "
            "özellikler seçim adayı olarak işaretlendi."
        )

    result = result.sort_values(
        "Importance",
        ascending=False
    )

    st.dataframe(
        result.round(6),
        hide_index=True
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Seçilen Özellik",
        int(result["Selected"].sum())
    )

    c2.metric(
        "Elenen Özellik",
        int((~result["Selected"]).sum())
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.barplot(
        data=result.head(25),
        x="Importance",
        y="Feature",
        hue="Selected",
        dodge=False,
        ax=ax
    )

    show_figure(fig)

    st.warning(
        "Bir modelin feature importance sonucu "
        "nedensellik kanıtı değildir. Random Forest "
        "önem skorları yüksek kardinaliteli özelliklerden "
        "ve ilişkili girdilerden etkilenebilir."
    )


# ==========================================
# 9. PCA VERI HAZIRLAMA
# ==========================================

def prepare_pca_data(df, columns, scaling):

    data = create_features(df)

    imputer = SimpleImputer(
        strategy="median"
    )

    X = imputer.fit_transform(
        data[columns]
    )

    if scaling:

        scaler = StandardScaler()

        X = scaler.fit_transform(X)

    return X


# ==========================================
# 10. PCA ANA ANALIZ
# ==========================================

def render_pca(df):

    st.header(
        "PCA - Principal Component Analysis"
    )
    st.caption('Varyansı koruyan bileşenler üretir; hedef etiketi kullanmaz.')

    available_columns = [
        "Age",
        "Fare",
        "SibSp",
        "Parch",
        "FamilySize",
        "FarePerPerson",
        "LogFare"
    ]

    columns = st.multiselect(
        "PCA uygulanacak değişkenler",
        available_columns,
        default=[
            "Age",
            "Fare",
            "SibSp",
            "Parch"
        ],
        key="pca_columns"
    )

    if len(columns) < 2:

        st.warning(
            "En az iki özellik seçiniz."
        )

        return

    scaling = st.checkbox(
        "StandardScaler uygula",
        value=True,
        key="pca_scaling"
    )

    X = prepare_pca_data(
        df,
        columns,
        scaling
    )

    max_components = min(
        X.shape[0],
        X.shape[1]
    )

    if max_components < 2:

        st.warning(
            "PCA için yeterli veri bulunamadı."
        )

        return

    pca_full = PCA(
        n_components=max_components
    )

    pca_full.fit(X)

    explained = (
        pca_full.explained_variance_ratio_
    )

    cumulative = np.cumsum(explained)

    eigenvalues = (
        pca_full.explained_variance_
    )

    st.subheader("PCA Öncesi Veri Matrisi")
    st.caption('Varyansı koruyan bileşenler üretir; hedef etiketi kullanmaz.')

    st.dataframe(
        pd.DataFrame(
            X,
            columns=columns
        ).head(15).round(4)
    )

    st.subheader("Kovaryans Matrisi")

    covariance = np.cov(
        X,
        rowvar=False,
        ddof=1
    )

    covariance_df = pd.DataFrame(
        covariance,
        index=columns,
        columns=columns
    )

    st.dataframe(
        covariance_df.round(4)
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        covariance_df,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    show_figure(fig)

    st.subheader(
        "Eigenvalues ve Explained Variance"
    )

    variance_table = pd.DataFrame({
        "Component": [
            f"PC{i + 1}"
            for i in range(max_components)
        ],
        "Eigenvalue": eigenvalues,
        "Explained Variance (%)":
            explained * 100,
        "Cumulative Variance (%)":
            cumulative * 100
    })

    st.dataframe(
        variance_table.round(4),
        hide_index=True
    )

    st.latex(
        r"ExplainedVarianceRatio_i="
        r"\frac{\lambda_i}"
        r"{\sum_j\lambda_j}"
    )

    st.subheader("Scree Plot")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        range(1, max_components + 1),
        eigenvalues,
        marker="o"
    )

    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Eigenvalue")

    ax.set_xticks(
        range(1, max_components + 1)
    )

    ax.grid(alpha=0.3)

    show_figure(fig)

    st.subheader(
        "Explained ve Cumulative Variance"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        range(1, max_components + 1),
        explained * 100,
        alpha=0.7,
        label="Explained Variance"
    )

    ax.plot(
        range(1, max_components + 1),
        cumulative * 100,
        marker="o",
        color="red",
        label="Cumulative Variance"
    )

    ax.axhline(
        95,
        linestyle="--",
        color="green",
        label="%95"
    )

    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance (%)")
    ax.set_ylim(0, 105)

    ax.legend()

    show_figure(fig)

    variance_target = st.slider(
        "Korunacak varyans hedefi (%)",
        50,
        100,
        95
    )

    recommended = min(
        max_components,
        int(
            np.searchsorted(
                cumulative,
                variance_target / 100
            ) + 1
        )
    )

    st.metric(
        "Hedef İçin Gereken Bileşen",
        recommended
    )

    n_components = st.slider(
        "Kullanılacak bileşen sayısı",
        1,
        max_components,
        min(2, max_components),
        key="pca_n_components"
    )

    pca = PCA(
        n_components=n_components
    )

    transformed = pca.fit_transform(X)

    pc_columns = [
        f"PC{i + 1}"
        for i in range(n_components)
    ]

    transformed_df = pd.DataFrame(
        transformed,
        columns=pc_columns,
        index=df.index
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Orijinal Boyut",
        X.shape[1]
    )

    c2.metric(
        "Yeni Boyut",
        transformed.shape[1]
    )

    c3.metric(
        "Korunan Varyans",
        f"%{pca.explained_variance_ratio_.sum() * 100:.2f}"
    )

    st.subheader("PCA Sonrası Veri")
    st.caption('Varyansı koruyan bileşenler üretir; hedef etiketi kullanmaz.')

    st.dataframe(
        transformed_df.head(20).round(4)
    )

    st.subheader("Principal Axes - Özvektörler")

    components = pd.DataFrame(
        pca.components_.T,
        index=columns,
        columns=pc_columns
    )

    st.dataframe(
        components.round(4)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.heatmap(
        components,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    show_figure(fig)

    st.subheader("PCA Loadings")
    st.caption('Varyansı koruyan bileşenler üretir; hedef etiketi kullanmaz.')

    loadings = (
        pca.components_.T
        * np.sqrt(pca.explained_variance_)
    )

    loadings_df = pd.DataFrame(
        loadings,
        index=columns,
        columns=pc_columns
    )

    st.dataframe(
        loadings_df.round(4)
    )

    st.caption(
        "Özvektörler ve loadings aynı şey değildir. "
        "Burada loadings, özvektörlerin ilgili "
        "özdeğerin kareköküyle çarpılmasıdır."
    )

    # PCA sonrası iki boyutlu görselleştirme
    if n_components >= 2:

        st.subheader("PC1 - PC2 Scatter Plot")

        plot_data = transformed_df.copy()

        plot_data["Survived"] = (
            df["Survived"]
        )

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        sns.scatterplot(
            data=plot_data,
            x="PC1",
            y="PC2",
            hue="Survived",
            alpha=0.65,
            ax=ax
        )

        ax.set_xlabel(
            f"PC1 (%{explained[0] * 100:.2f})"
        )

        ax.set_ylabel(
            f"PC2 (%{explained[1] * 100:.2f})"
        )

        show_figure(fig)

    # Reconstruction
    st.subheader("PCA Reconstruction")
    st.caption('Varyansı koruyan bileşenler üretir; hedef etiketi kullanmaz.')

    reconstructed = pca.inverse_transform(
        transformed
    )

    reconstruction_error = np.mean(
        (X - reconstructed) ** 2
    )

    st.latex(
        r"\hat{X}=ZV_k^T+\mu"
    )

    st.latex(
        r"MSE=\frac{1}{nd}"
        r"\sum_{i=1}^{n}"
        r"\sum_{j=1}^{d}"
        r"(x_{ij}-\hat{x}_{ij})^2"
    )

    st.metric(
        "Reconstruction MSE",
        f"{reconstruction_error:.6f}"
    )

    st.caption(
        "Reconstruction hatası PCA'ya giren "
        "ölçekte hesaplanmıştır."
    )

    st.dataframe(
        pd.DataFrame(
            reconstructed,
            columns=columns
        ).head(15).round(4)
    )

    st.download_button(
        "PCA CSV İndir",
        data=transformed_df.to_csv(index=False),
        file_name="titanic_week07_pca.csv",
        mime="text/csv"
    )

    st.warning(
        "PCA yüksek varyansı korur. "
        "Hayatta kalma tahmini açısından en önemli "
        "bilgileri koruduğunu garanti etmez."
    )


# ==========================================
# 11. MATEMATIK LABORATUVARI - PCA
# ==========================================

def render_math_lab():

    st.header(
        "PCA Matematik Laboratuvarı"
    )
    st.caption('Varyansı koruyan bileşenler üretir; hedef etiketi kullanmaz.')

    defaults = pd.DataFrame({
        "X1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "X2": [2.0, 4.0, 6.0, 8.0, 10.0]
    })

    edited = st.data_editor(
        defaults,
        num_rows="dynamic",
        hide_index=True,
        key="pca_math_editor"
    )

    edited = edited.apply(
        pd.to_numeric,
        errors="coerce"
    ).dropna()

    if len(edited) < 2:

        st.warning(
            "En az iki gözlem giriniz."
        )

        return

    X = edited.to_numpy(dtype=float)

    n = X.shape[0]

    scale = st.checkbox(
        "Matematik örneğinde standardizasyon",
        value=False,
        key="math_pca_scale"
    )

    if scale:

        X = StandardScaler().fit_transform(X)

    st.subheader("Adım 1 - Veri Matrisi")

    st.dataframe(
        pd.DataFrame(
            X,
            columns=["X1", "X2"]
        ).round(4)
    )

    st.subheader("Adım 2 - Ortalamalar")

    means = X.mean(axis=0)

    c1, c2 = st.columns(2)

    c1.metric(
        "Mean X1",
        f"{means[0]:.4f}"
    )

    c2.metric(
        "Mean X2",
        f"{means[1]:.4f}"
    )

    st.subheader(
        "Adım 3 - Mean Centering"
    )

    centered = X - means

    st.latex(
        r"X_c=X-\mu"
    )

    st.dataframe(
        pd.DataFrame(
            centered,
            columns=["X1", "X2"]
        ).round(4)
    )

    st.subheader(
        "Adım 4 - Transpose"
    )

    st.latex(r"X_c^T")

    st.dataframe(
        pd.DataFrame(
            centered.T
        ).round(4)
    )

    st.subheader(
        "Adım 5 - Matris Çarpımı"
    )

    product = centered.T @ centered

    st.latex(
        r"X_c^TX_c"
    )

    st.dataframe(
        pd.DataFrame(product).round(4)
    )

    st.subheader(
        "Adım 6 - Kovaryans Matrisi"
    )

    covariance = product / (n - 1)

    st.latex(
        r"S=\frac{X_c^TX_c}{n-1}"
    )

    st.dataframe(
        pd.DataFrame(
            covariance,
            index=["X1", "X2"],
            columns=["X1", "X2"]
        ).round(4)
    )

    a = covariance[0, 0]
    b = covariance[0, 1]
    c = covariance[1, 0]
    d = covariance[1, 1]

    st.subheader(
        "Adım 7 - Karakteristik Denklem"
    )

    st.latex(
        r"\det(S-\lambda I)=0"
    )

    st.latex(
        r"\begin{vmatrix}"
        r"a-\lambda & b\\"
        r"c & d-\lambda"
        r"\end{vmatrix}=0"
    )

    st.latex(
        r"(a-\lambda)(d-\lambda)-bc=0"
    )

    trace = a + d

    determinant = a * d - b * c

    st.latex(
        r"\lambda^2-(a+d)\lambda+(ad-bc)=0"
    )

    st.latex(
        rf"\lambda^2-({trace:.4f})\lambda"
        rf"+({determinant:.4f})=0"
    )

    st.subheader(
        "Adım 8 - Eigenvalues"
    )

    discriminant = max(
        0.0,
        trace ** 2 - 4 * determinant
    )

    lambda1 = (
        trace + np.sqrt(discriminant)
    ) / 2

    lambda2 = (
        trace - np.sqrt(discriminant)
    ) / 2

    st.latex(
        r"\lambda_{1,2}="
        r"\frac{tr(S)\pm"
        r"\sqrt{tr(S)^2-4\det(S)}}{2}"
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Eigenvalue 1",
        f"{lambda1:.6f}"
    )

    c2.metric(
        "Eigenvalue 2",
        f"{lambda2:.6f}"
    )

    st.subheader(
        "Adım 9 - Eigenvectors"
    )

    eigenvalues, eigenvectors = (
        np.linalg.eigh(covariance)
    )

    order = np.argsort(
        eigenvalues
    )[::-1]

    eigenvalues = eigenvalues[order]

    eigenvectors = eigenvectors[:, order]

    st.latex(
        r"Sv=\lambda v"
    )

    st.latex(
        r"(S-\lambda I)v=0"
    )

    st.dataframe(
        pd.DataFrame(
            eigenvectors,
            index=["X1", "X2"],
            columns=["v1", "v2"]
        ).round(6)
    )

    st.subheader(
        "Özvektör Doğrulaması"
    )

    verification = []

    for i in range(2):

        v = eigenvectors[:, i]

        left = covariance @ v

        right = eigenvalues[i] * v

        verification.append({
            "Eigenvector": f"v{i + 1}",
            "Eigenvalue": eigenvalues[i],
            "Norm": np.linalg.norm(v),
            "Verification":
                np.allclose(left, right)
        })

    st.dataframe(
        pd.DataFrame(
            verification
        ).round(6),
        hide_index=True
    )

    st.subheader(
        "Adım 10 - Explained Variance"
    )

    total_variance = eigenvalues.sum()

    if total_variance <= 0:

        st.warning(
            "Toplam varyans sıfır. "
            "PCA varyans oranı hesaplanamaz."
        )

        return

    ratios = (
        np.maximum(eigenvalues, 0)
        / total_variance
    )

    st.latex(
        r"EVR_i=\frac{\lambda_i}"
        r"{\lambda_1+\lambda_2}"
    )

    st.dataframe(
        pd.DataFrame({
            "Component": ["PC1", "PC2"],
            "Eigenvalue": eigenvalues,
            "Explained Variance (%)":
                ratios * 100
        }).round(6),
        hide_index=True
    )

    st.subheader(
        "Adım 11 - Projection"
    )

    n_components = st.radio(
        "Korunacak bileşen",
        [1, 2],
        horizontal=True,
        key="math_pca_components"
    )

    W = eigenvectors[:, :n_components]

    Z = centered @ W

    st.latex(
        r"Z=X_cW"
    )

    st.write("Projection Matrix W")

    st.dataframe(
        pd.DataFrame(W).round(6)
    )

    st.write("Dönüştürülmüş Veri Z")

    st.dataframe(
        pd.DataFrame(
            Z,
            columns=[
                f"PC{i + 1}"
                for i in range(n_components)
            ]
        ).round(6)
    )

    st.subheader(
        "Adım 12 - Scikit-learn Karşılaştırması"
    )

    sklearn_pca = PCA(
        n_components=n_components
    )

    sklearn_result = (
        sklearn_pca.fit_transform(X)
    )

    st.dataframe(
        pd.DataFrame({
            "Manual PC1": Z[:, 0],
            "Sklearn PC1": sklearn_result[:, 0]
        }).round(6)
    )

    st.caption(
        "Özvektörlerin işaretleri ters olabilir. "
        "Bu durum PCA sonucunun matematiksel "
        "olarak hatalı olduğu anlamına gelmez. "
        "Eşit özdeğerlerde eksen seçimi de değişebilir."
    )

    st.subheader(
        "Adım 13 - Reconstruction"
    )

    reconstructed = Z @ W.T + means

    st.latex(
        r"\hat{X}=ZW^T+\mu"
    )

    st.dataframe(
        pd.DataFrame(
            reconstructed,
            columns=["X1", "X2"]
        ).round(6)
    )

    error = np.mean(
        (X - reconstructed) ** 2
    )

    st.metric(
        "Reconstruction MSE",
        f"{error:.8f}"
    )

    st.subheader(
        "Adım 14 - PCA Görselleştirme"
    )
    st.caption('Varyansı koruyan bileşenler üretir; hedef etiketi kullanmaz.')

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.scatter(
        centered[:, 0],
        centered[:, 1],
        s=80,
        label="Merkezlenmiş Veri"
    )

    colors = ["red", "green"]

    for i in range(2):

        vector = (
            eigenvectors[:, i]
            * np.sqrt(
                max(eigenvalues[i], 0)
            )
        )

        ax.quiver(
            0,
            0,
            vector[0],
            vector[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=colors[i],
            width=0.008,
            label=f"PC{i + 1}"
        )

    ax.axhline(
        0,
        color="gray",
        alpha=0.4
    )

    ax.axvline(
        0,
        color="gray",
        alpha=0.4
    )

    ax.set_xlabel("X1")
    ax.set_ylabel("X2")

    ax.set_aspect(
        "equal",
        adjustable="datalim"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    show_figure(fig)


# ==========================================
# 12. FEATURE SELECTION KARSILASTIRMA
# ==========================================

def render_selection_comparison(X, y):

    st.header(
        "Feature Selection Yöntemleri Karşılaştırması"
    )

    k = st.slider(
        "Seçilecek özellik sayısı",
        1,
        X.shape[1],
        min(10, X.shape[1]),
        key="comparison_k"
    )

    if not st.button(
        "Yöntemleri Karşılaştır"
    ):

        return

    with st.spinner(
        "Özellik seçim yöntemleri çalıştırılıyor..."
    ):

        # ANOVA
        anova = SelectKBest(
            f_classif,
            k=k
        )

        anova.fit(X, y)

        # Mutual Information
        discrete_mask = np.array([
            (
                X[col].isin([0, 1]).all()
                or col in [
                    "SibSp",
                    "Parch",
                    "FamilySize"
                ]
            )
            for col in X.columns
        ])

        def mi_score(features, target):

            return mutual_info_classif(
                features,
                target,
                discrete_features=discrete_mask,
                random_state=RANDOM_STATE
            )

        mi = SelectKBest(
            mi_score,
            k=k
        )

        mi.fit(X, y)

        # StandardScaler
        X_scaled = (
            StandardScaler().fit_transform(X)
        )

        # RFE
        rfe = RFE(
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ),
            n_features_to_select=k
        )

        rfe.fit(X_scaled, y)

        # Random Forest
        rf = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        rf.fit(X, y)

        rf_selected = np.zeros(
            X.shape[1],
            dtype=bool
        )

        rf_indices = np.argsort(
            rf.feature_importances_
        )[-k:]

        rf_selected[rf_indices] = True

        # L1 Logistic Regression
        l1 = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=0.1,
            max_iter=2000,
            random_state=RANDOM_STATE
        )

        l1.fit(X_scaled, y)

        l1_selected = (
            np.abs(l1.coef_[0]) > 1e-8
        )

    result = pd.DataFrame({
        "Feature": X.columns,
        "ANOVA": anova.get_support(),
        "Mutual Information": mi.get_support(),
        "RFE": rfe.get_support(),
        "Random Forest": rf_selected,
        "L1": l1_selected
    })

    method_columns = [
        "ANOVA",
        "Mutual Information",
        "RFE",
        "Random Forest",
        "L1"
    ]

    result["Selection Count"] = (
        result[method_columns].sum(axis=1)
    )

    result = result.sort_values(
        "Selection Count",
        ascending=False
    )

    st.dataframe(
        result,
        hide_index=True
    )

    st.subheader(
        "Yöntemlerin Seçim Matrisi"
    )

    heatmap_data = (
        result.set_index("Feature")[
            method_columns
        ].astype(int)
    )

    fig, ax = plt.subplots(
        figsize=(10, 10)
    )

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        cbar=False,
        ax=ax
    )

    show_figure(fig)

    st.subheader(
        "En Fazla Seçilen Özellikler"
    )

    st.bar_chart(
        result.set_index("Feature")[
            "Selection Count"
        ],
        horizontal=True
    )

    st.warning(
        "Bir özelliğin birden fazla yöntem "
        "tarafından seçilmesi kesin olarak "
        "en iyi özellik olduğunu göstermez. "
        "Nihai karar Cross Validation ile verilmelidir."
    )

    st.caption(
        "L1 yöntemi sabit sayıda özellik seçmez. "
        "Diğer yöntemler burada seçilen k değerine "
        "göre karşılaştırılmıştır."
    )


# ==========================================
# 13. HAFTALIK OZET
# ==========================================

def render_summary():

    st.header("Hafta 07 - Haftalık Özet")

    summary = pd.DataFrame({
        "Yöntem": [
            "Feature Engineering",
            "Variance Threshold",
            "Chi-Square",
            "ANOVA F-Test",
            "Mutual Information",
            "RFE",
            "L1 Regularization",
            "Random Forest Importance",
            "PCA",
            "Eigenvalue",
            "Eigenvector",
            "Explained Variance",
            "Reconstruction Error"
        ],
        "Kategori": [
            "Feature Engineering",
            "Filter",
            "Filter",
            "Filter",
            "Filter",
            "Wrapper",
            "Embedded",
            "Embedded",
            "Feature Extraction",
            "PCA Mathematics",
            "PCA Mathematics",
            "PCA Evaluation",
            "PCA Evaluation"
        ],
        "Amaç": [
            "Yeni özellik oluşturmak",
            "Düşük varyanslı özellikleri belirlemek",
            "Kategorik ilişkileri değerlendirmek",
            "Sınıflar arası farkı ölçmek",
            "Değişkenler arası bilgi ilişkisini ölçmek",
            "Özellikleri model ile sırayla elemek",
            "Bazı katsayıları sıfırlamak",
            "Ağaç tabanlı özellik önemi",
            "Boyut indirgemek",
            "Bileşenin taşıdığı varyansı ölçmek",
            "Temel bileşen yönünü belirlemek",
            "Korunan varyans oranını ölçmek",
            "Boyut indirgeme kaynaklı kaybı ölçmek"
        ]
    })

    st.dataframe(
        summary,
        hide_index=True
    )

    st.subheader(
        "Titanic Proje Kararları"
    )

    decisions = pd.DataFrame({
        "Feature": [
            "PassengerId",
            "Name",
            "Ticket",
            "Cabin",
            "Title",
            "Deck",
            "HasCabin",
            "FamilySize",
            "IsAlone",
            "FarePerPerson",
            "LogFare",
            "AgeGroup",
            "FamilyGroup",
            "IsChild",
            "PCA Components"
        ],
        "Karar": [
            "Model girdisi olarak kullanılmayacak",
            "Ham hali yerine Title araştırılacak",
            "Ham hali kullanılmayacak",
            "HasCabin ve Deck oluşturuldu",
            "Model adayı",
            "Model adayı",
            "Model adayı",
            "Model adayı",
            "Model adayı",
            "Model adayı",
            "Model adayı",
            "Model adayı",
            "Model adayı",
            "Model adayı",
            "Alternatif model girdisi"
        ]
    })

    st.dataframe(
        decisions,
        hide_index=True
    )

    st.info(
        "Feature Selection mevcut özelliklerden "
        "seçim yapar. PCA ise mevcut özelliklerden "
        "yeni bileşenler üretir."
    )

    st.warning(
        "Bu hafta nihai model özellikleri "
        "kesinleştirilmedi. Tüm seçim işlemleri "
        "eğitim verisi üzerinde keşif amaçlıdır."
    )

    st.success(
        "Sıradaki ders: Hafta 08 - Eğitim Hazırlığı"
    )


# ==========================================
# 14. STREAMLIT ANA EKRAN
# ==========================================

def render(df):

    st.title(
        "Hafta 07 - Feature Engineering ve PCA"
    )
    st.caption('Ders akışındaki yeri: Özellik üretme, seçme ve çıkarma yöntemleri öğrenilir; hangilerinin yararlı olduğu daha sonra ölçülecek.')

    st.markdown('**Amaç:** Yeni özellik üretmek, özellik seçmek ve boyut azaltmak.\n\n**Neden gerekli?** Ham sütunlar her zaman en yararlı temsili sunmaz; gereksiz boyutlar öğrenmeyi zorlaştırabilir.\n\n**Titanic uygulaması:** Eğitim kümesinde Feature Engineering, RFE, model tabanlı seçim ve PCA karşılaştırılır.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('FamilySize, IsAlone, Title ve HasCabin aday özelliklerdir. RFE ve PCA dahil yöntemlerin katkısı sonraki doğrulama deneylerinde ölçülecek.')
    st.caption('FamilySize, IsAlone, Title ve HasCabin aday özelliklerdir. RFE ve PCA dahil yöntemlerin katkısı sonraki doğrulama deneylerinde ölçülecek.')

    train_df, test_df = split_data(df)

    train_df = train_df.copy()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Toplam Veri",
        len(df)
    )

    c2.metric(
        "Eğitim Verisi",
        len(train_df)
    )

    c3.metric(
        "Ayrılan Test Verisi",
        len(test_df)
    )

    st.info(
        "Feature Engineering, Feature Selection "
        "ve PCA analizleri eğitim alt kümesi "
        "üzerinde gerçekleştirilmektedir."
    )

    use_engineered = st.checkbox(
        "Yeni oluşturulan özellikleri "
        "Feature Selection analizine dahil et",
        value=True
    )

    sections = [
        "Feature Engineering",
        "Variance Threshold",
        "Filter Methods",
        "Wrapper - RFE",
        "Embedded Methods",
        "Yöntem Karşılaştırması",
        "PCA",
        "PCA Matematik Laboratuvarı",
        "Haftalık Özet"
    ]

    selected = st.radio(
        "Analiz Bölümü",
        sections,
        horizontal=True,
        key="week07_section"
    )

    st.divider()

    if selected == "Feature Engineering":

        render_feature_engineering(train_df)

    elif selected == "PCA":

        render_pca(train_df)

    elif selected == "PCA Matematik Laboratuvarı":

        render_math_lab()

    elif selected == "Haftalık Özet":

        render_summary()

    else:

        X, y = prepare_features(
            train_df,
            use_engineered=use_engineered
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Feature Sayısı",
            X.shape[1]
        )

        c2.metric(
            "Gözlem Sayısı",
            X.shape[0]
        )

        with st.expander(
            "Hazırlanan Feature Matrisi"
        ):

            st.dataframe(
                X.head(20).round(4)
            )

        if selected == "Variance Threshold":

            render_variance_threshold(X)

        elif selected == "Filter Methods":

            render_filter_methods(X, y)

        elif selected == "Wrapper - RFE":

            render_wrapper_methods(X, y)

        elif selected == "Embedded Methods":

            render_embedded_methods(X, y)

        elif selected == "Yöntem Karşılaştırması":

            render_selection_comparison(X, y)
