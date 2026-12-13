
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    KFold,
    StratifiedKFold,
    LeaveOneOut,
    cross_validate
)

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
from sklearn.decomposition import PCA

from imblearn.over_sampling import (
    RandomOverSampler,
    SMOTE,
    SMOTENC
)

from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline


# ==================================================
# 1. FEATURE ENGINEERING
# ==================================================

def create_features(df):

    result = df.copy()

    result["FamilySize"] = (
        result["SibSp"]
        + result["Parch"]
        + 1
    )

    result["IsAlone"] = (
        result["FamilySize"] == 1
    ).astype(int)

    result["Title"] = (
        result["Name"]
        .str.extract(
            r",\s*([^.]*)\.",
            expand=False
        )
        .str.strip()
        .fillna("Unknown")
    )

    result["HasCabin"] = (
        result["Cabin"]
        .notna()
        .astype(int)
    )

    result["Deck"] = (
        result["Cabin"]
        .str[0]
        .fillna("Unknown")
    )

    result["LogFare"] = np.log1p(
        result["Fare"]
    )

    result["FarePerPerson"] = (
        result["Fare"]
        / result["FamilySize"]
    )

    return result


# ==================================================
# 2. FEATURE VE TARGET HAZIRLAMA
# ==================================================

def prepare_features(df, engineered=True):

    if engineered:

        data = create_features(df)

        numerical_features = [
            "Age",
            "LogFare",
            "SibSp",
            "Parch",
            "FamilySize",
            "FarePerPerson"
        ]

        categorical_features = [
            "Sex",
            "Embarked",
            "Pclass",
            "Title",
            "Deck",
            "IsAlone",
            "HasCabin"
        ]

    else:

        data = df.copy()

        numerical_features = [
            "Age",
            "Fare",
            "SibSp",
            "Parch"
        ]

        categorical_features = [
            "Sex",
            "Embarked",
            "Pclass"
        ]

    selected_features = (
        numerical_features
        + categorical_features
    )

    X = data[selected_features].copy()
    y = data["Survived"].copy()

    return (
        X,
        y,
        numerical_features,
        categorical_features
    )


# ==================================================
# 3. TRAIN TEST SPLIT
# ==================================================

def split_data(
    X,
    y,
    test_size=0.20,
    stratified=True,
    random_state=42
):

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratified else None
    )


# ==================================================
# 4. CLASS DISTRIBUTION
# ==================================================

def class_distribution(y):

    counts = (
        pd.Series(y)
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    percentages = (
        counts / counts.sum() * 100
    )

    return pd.DataFrame({
        "Class": counts.index,
        "Count": counts.values,
        "Percentage (%)": percentages.values
    })


def compare_class_distributions(
    y,
    y_train,
    y_test
):

    distributions = []

    for name, values in [
        ("Full Data", y),
        ("Train", y_train),
        ("Test", y_test)
    ]:

        distribution = class_distribution(values)

        distribution["Dataset"] = name

        distributions.append(distribution)

    return pd.concat(
        distributions,
        ignore_index=True
    )


# ==================================================
# 5. PREPROCESSING PIPELINE
# ==================================================

def create_preprocessor(
    numerical_features,
    categorical_features
):

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    return preprocessor


# ==================================================
# 6. SMOTENC ICIN ON HAZIRLIK
# ==================================================

def create_smotenc_preprocessor(
    numerical_features,
    categorical_features
):

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ],
        verbose_feature_names_out=False
    )

    # SMOTENC kategorik sutunlari isimleriyle
    # taniyabilsin.
    preprocessor.set_output(
        transform="pandas"
    )

    return preprocessor


def create_smotenc_encoder(
    numerical_features,
    categorical_features
):

    return ColumnTransformer([
        (
            "numerical",
            "passthrough",
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        )
    ])


# ==================================================
# 7. SAMPLING METHODS
# ==================================================

def create_sampler(method):

    if method == "Random Oversampling":

        return RandomOverSampler(
            random_state=42
        )

    elif method == "Random Undersampling":

        return RandomUnderSampler(
            random_state=42
        )

    elif method == "SMOTE":

        return SMOTE(
            random_state=42,
            k_neighbors=5
        )

    return None


# ==================================================
# 8. CROSS VALIDATION
# ==================================================

def create_cv(
    method="Stratified K-Fold",
    n_splits=5
):

    if method == "K-Fold":

        return KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

    elif method == "Leave-One-Out":

        return LeaveOneOut()

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )


def get_fold_details(
    X_train,
    y_train,
    cv
):

    rows = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train),
        start=1
    ):

        fold_train = y_train.iloc[train_idx]
        fold_val = y_train.iloc[val_idx]

        rows.append({
            "Fold": fold,
            "Train Count": len(train_idx),
            "Validation Count": len(val_idx),
            "Train Class 0": (
                fold_train == 0
            ).sum(),
            "Train Class 1": (
                fold_train == 1
            ).sum(),
            "Validation Class 0": (
                fold_val == 0
            ).sum(),
            "Validation Class 1": (
                fold_val == 1
            ).sum(),
            "Train Survival (%)": (
                fold_train.mean() * 100
            ),
            "Validation Survival (%)": (
                fold_val.mean() * 100
            )
        })

    return pd.DataFrame(rows)


# ==================================================
# 9. MODEL PIPELINE
# ==================================================

def create_model_pipeline(
    numerical_features,
    categorical_features,
    sampling_method="None",
    selection_method="None",
    n_features=5
):

    steps = []

    if sampling_method == "SMOTENC":

        preprocessor = create_smotenc_preprocessor(
            numerical_features,
            categorical_features
        )

        steps.append((
            "preprocessor",
            preprocessor
        ))

        steps.append((
            "sampler",
            SMOTENC(
                categorical_features=(
                    categorical_features
                ),
                random_state=42,
                k_neighbors=5
            )
        ))

        steps.append((
            "encoder",
            create_smotenc_encoder(
                numerical_features,
                categorical_features
            )
        ))

    else:

        preprocessor = create_preprocessor(
            numerical_features,
            categorical_features
        )

        steps.append((
            "preprocessor",
            preprocessor
        ))

        sampler = create_sampler(
            sampling_method
        )

        if sampler is not None:

            steps.append((
                "sampler",
                sampler
            ))

    # Feature Selection
    if selection_method == "RFE":

        steps.append((
            "selection",
            RFE(
                estimator=LogisticRegression(
                    max_iter=2000,
                    random_state=42
                ),
                n_features_to_select=n_features,
                step=1
            )
        ))

    # Feature Extraction
    elif selection_method == "PCA":

        steps.append((
            "pca",
            PCA(
                n_components=0.95,
                svd_solver="full"
            )
        ))

    # Final Model
    steps.append((
        "model",
        LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    ))

    return ImbPipeline(steps)


# ==================================================
# 10. MODEL EVALUATION WITH CROSS VALIDATION
# ==================================================

def evaluate_cv(
    pipeline,
    X_train,
    y_train,
    cv
):

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1,
        error_score="raise"
    )

    fold_results = pd.DataFrame({
        "Fold": np.arange(
            1,
            len(results["test_accuracy"]) + 1
        ),
        "Train Accuracy": (
            results["train_accuracy"]
        ),
        "Validation Accuracy": (
            results["test_accuracy"]
        ),
        "Precision": (
            results["test_precision"]
        ),
        "Recall": (
            results["test_recall"]
        ),
        "F1": (
            results["test_f1"]
        ),
        "ROC-AUC": (
            results["test_roc_auc"]
        ),
        "Fit Time": (
            results["fit_time"]
        )
    })

    return fold_results


# ==================================================
# 11. VISUALIZATION
# ==================================================

def plot_class_distribution(
    y_before,
    y_after,
    title_before="Before",
    title_after="After"
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4)
    )

    for ax, values, title in [
        (axes[0], y_before, title_before),
        (axes[1], y_after, title_after)
    ]:

        counts = (
            pd.Series(values)
            .value_counts()
            .reindex([0, 1], fill_value=0)
        )

        bars = ax.bar(
            ["Not Survived", "Survived"],
            counts.values,
            color=["steelblue", "seagreen"]
        )

        ax.bar_label(bars)

        ax.set_title(title)
        ax.set_ylabel("Passenger Count")
        ax.set_ylim(
            0,
            max(counts.max() * 1.15, 1)
        )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


def plot_cv_folds(
    X_train,
    y_train,
    cv
):

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train)
    ):

        ax.scatter(
            train_idx,
            np.full(len(train_idx), fold),
            marker="|",
            s=100,
            color="seagreen",
            label="Train" if fold == 0 else None
        )

        ax.scatter(
            val_idx,
            np.full(len(val_idx), fold),
            marker="|",
            s=100,
            color="darkorange",
            label=(
                "Validation"
                if fold == 0
                else None
            )
        )

    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Fold")

    ax.set_yticks(
        range(cv.get_n_splits(X_train, y_train))
    )

    ax.set_yticklabels([
        f"Fold {i + 1}"
        for i in range(
            cv.get_n_splits(X_train, y_train)
        )
    ])

    ax.invert_yaxis()
    ax.legend()

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==================================================
# 12. STREAMLIT RENDER
# ==================================================

def explain(title, body):
    st.markdown(f"**Nedir, neden kullanıyoruz?** {body}")
    with st.popover(f"ℹ️ {title} — proje katkısı"):
        st.write("Bu yöntem eğitim hazırlığı veya doğrulama içindir. Nihai tercih, eğitim kümesindeki karşılaştırmalı doğrulama sonuçlarına göre yapılır; bağımsız test bu seçime katılmaz.")


def interpret_cv(results):
    train = results["Train Accuracy"]
    val = results["Validation Accuracy"]
    gap = 100*(train.mean()-val.mean())
    st.markdown(f"**Sonuçları nasıl yorumlamalıyız?** Ortalama eğitim doğruluğu %{100*train.mean():.2f}, doğrulama doğruluğu %{100*val.mean():.2f}. Aradaki fark {gap:+.2f} yüzde puan. Eğitim doğruluğunun belirgin yüksek olması aşırı öğrenme belirtisi olabilir, tek başına kanıt değildir. Doğrulama doğruluğu %{100*val.min():.2f}–%{100*val.max():.2f} arasında; standart sapma {100*val.std(ddof=0):.2f} yüzde puan. Fold'lar arası değişim modelin farklı bölmelere duyarlılığını gösterir. Fold numarası eğitim zamanı veya epoch değildir; çizgi grafiği varsa X ekseni fold numarasını gösterir.")
    st.caption(f"Accuracy: tüm doğru tahminler; Precision: yaşadı tahminlerinin doğruluğu; Recall: gerçekten yaşayanların yakalanma oranı; F1: precision ve recall harmonik ortalaması (ortalama F1={results['F1'].mean():.4f}); ROC-AUC: sınıfları skorla ayırma gücü; Fit Time: eğitim süresi (saniye). Bunlar CV skorlarıdır, bağımsız test sonucu değildir.")


def interpret_comparison(table, title):
    best = table.loc[table['F1'].idxmax()]
    baseline = table.loc[table['Method']=='None'].iloc[0]
    delta = 100*(best['F1']-baseline['F1'])
    st.markdown(f"**{title} karşılaştırma grafiği:** X ekseni yöntemleri, Y ekseni beş fold'un ortalama skorlarını gösterir (0.80 = %80). F1'e göre en yüksek gözlenen sonuç {best['Method']} ({best['F1']:.4f}); işlemsiz None temel sonucu {baseline['F1']:.4f}. Fark {delta:+.2f} yüzde puan. Accuracy, F1 ve ROC-AUC farklı ölçülerdir; yalnızca aynı metriğin yöntemler arasındaki değerlerini karşılaştırın. Küçük farklar kesin üstünlük kanıtı değildir; bu sonuç bağımsız test başarısı değildir.")
    if 'Recall' in table:
        recall_best = table.loc[table['Recall'].idxmax()]
        st.caption(f"En yüksek recall: {recall_best['Method']} ({recall_best['Recall']:.4f}). Daha fazla yaşayan yolcuyu yakalamak precision düşüşüyle birlikte olabilir; F1 bu dengeyi değerlendirmeye yardım eder.")


def render(df):

    st.title(
        "Hafta 08 - Eğitim Hazırlığı"
    )
    st.caption('Ders akışındaki yeri: Eğitim ve doğrulama düzenini kuruyoruz; bağımsız test nihai değerlendirmeye ayrılır.')

    st.markdown('**Amaç:** Güvenilir eğitim ve doğrulama düzeni kurmak.\n\n**Neden gerekli?** Test verisini eğitimde kullanmak veri sızıntısına ve yanıltıcı performansa neden olur.\n\n**Titanic uygulaması:** Stratified Split, Cross Validation, pipeline ve örnekleme yöntemleri incelenir.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('Bu ders %80/%20 stratified ayrım ve 5-fold CV yaklaşımını öğretir. Yeniden örneklemenin faydası doğrulama deneyleriyle değerlendirilecek.')
    st.caption('Bu ders %80/%20 stratified ayrım ve 5-fold CV yaklaşımını öğretir. Yeniden örneklemenin faydası doğrulama deneyleriyle değerlendirilecek.')

    st.markdown("""
    Bu hafta Titanic veri setini güvenli
    bir model eğitim sürecine hazırlıyoruz.

    - Train-Test Split
    - Stratified Split
    - Cross Validation
    - Sampling Methods
    - Pipeline
    - ColumnTransformer
    - Data Leakage
    """)

    # ----------------------------------------------
    # Sabit model gelistirme veri ayrimi
    # ----------------------------------------------

    engineered = st.checkbox(
        "Hafta 07 özellik mühendisliğini kullan",
        value=True
    )

    (
        X,
        y,
        numerical_features,
        categorical_features
    ) = prepare_features(
        df,
        engineered=engineered
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_data(
        X,
        y,
        test_size=0.20,
        stratified=True,
        random_state=42
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Toplam Veri", len(X))
    col2.metric("Train", len(X_train))
    col3.metric("Test", len(X_test))
    col4.metric("Ham Özellik", X.shape[1])

    st.info(
        "Model geliştirme deneyleri yalnızca "
        f"{len(X_train)} eğitim yolcusu üzerinde yapılır. "
        f"{len(X_test)} test yolcusu nihai değerlendirme "
        "için saklanır."
    )

    tabs = st.tabs([
        "Train-Test Split",
        "Cross Validation",
        "Sampling",
        "Pipeline",
        "RFE ve PCA",
        "Data Leakage",
        "Haftalık Özet"
    ])

    # ==============================================
    # TAB 1 - TRAIN TEST SPLIT
    # ==============================================

    with tabs[0]:

        st.header("Train-Test Split")
        explain("Train-Test Split", "Train modelin öğrendiği, Test ise en son bağımsız başarısını ölçtüğümüz yolculardır. Stratified Split, 0 (hayatta kalmadı) ve 1 (hayatta kaldı) oranlarını yaklaşık korur; sınıfları eşitlemez. Random State aynı ayrımı tekrar üretmek içindir, 42 özel bir matematiksel değer değildir.")

        st.caption(
            "Bu bölümdeki değişiklikler eğitim amaçlıdır. "
            "Diğer sekmeler sabit %80/%20 "
            "Stratified Split kullanır."
        )

        test_ratio = st.slider(
            "Test oranı",
            min_value=0.10,
            max_value=0.40,
            value=0.20,
            step=0.05
        )

        stratified = st.checkbox(
            "Stratified Split kullan",
            value=True
        )

        random_state = st.number_input(
            "Random State",
            min_value=0,
            max_value=1000,
            value=42
        )

        (
            X_demo_train,
            X_demo_test,
            y_demo_train,
            y_demo_test
        ) = split_data(
            X,
            y,
            test_size=test_ratio,
            stratified=stratified,
            random_state=int(random_state)
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Train Count",
            len(X_demo_train)
        )

        col2.metric(
            "Test Count",
            len(X_demo_test)
        )

        col3.metric(
            "Feature Count",
            X.shape[1]
        )
        st.write(f"**Ayrımın anlamı:** {len(X_demo_train)} yolcu (%{100*len(X_demo_train)/len(X):.2f}) eğitim, {len(X_demo_test)} yolcu (%{100*len(X_demo_test)/len(X):.2f}) test için ayrıldı. Feature Count hedef Survived hariç girdi sütunu sayısıdır.")

        st.progress(
            len(X_demo_train) / len(X)
        )

        distributions = (
            compare_class_distributions(
                y,
                y_demo_train,
                y_demo_test
            )
        )

        st.dataframe(
            distributions.round(3),
            use_container_width=True
        )

        fig, ax = plt.subplots(
            figsize=(9, 4)
        )

        sns.barplot(
            data=distributions,
            x="Dataset",
            y="Percentage (%)",
            hue="Class",
            ax=ax
        )

        ax.set_title(
            "Class Distribution Comparison"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)
        full_rate = 100*y.mean()
        train_rate = 100*y_demo_train.mean()
        test_rate = 100*y_demo_test.mean()
        st.markdown(f"**Grafikten ne anlamalıyız?** X ekseni veri kümelerini, Y ekseni gerçek sınıf yüzdelerini gösterir. 0 = hayatta kalmadı, 1 = hayatta kaldı. Tam veri %{full_rate:.2f}, eğitim %{train_rate:.2f}, test %{test_rate:.2f} hayatta kalma oranına sahip. Test ile tam veri arasındaki fark {abs(test_rate-full_rate):.2f} yüzde puandır. Çubukların benzer olması sınıf oranlarının korunduğunu gösterir; model başarısını göstermez.")
        st.caption("Stratified seçimini kapatıp Random State değerini değiştirerek oranların nasıl değişebildiğini gözlemleyin. Rastgele ayrım da bazen benzer oranlar üretebilir.")

        st.subheader("Train veri örneği")

        st.dataframe(
            X_demo_train.head(10)
        )

        st.subheader("Test veri örneği")

        st.dataframe(
            X_demo_test.head(10)
        )

        st.subheader("Veri kesişim kontrolü")

        intersection = set(
            X_demo_train.index
        ).intersection(
            X_demo_test.index
        )

        st.metric(
            "Ortak Satır Sayısı",
            len(intersection)
        )

        if len(intersection) == 0:

            st.success(
                "Train ve Test satırları ayrıdır."
            )

        else:

            st.error(
                "Train ve Test arasında "
                "ortak satır bulundu."
            )
        st.caption("Ortak satır sayısının sıfır olması aynı indeksin iki kümeye girmediğini gösterir; aile veya ortak bilet grupları gibi bağımlılıkları tek başına kontrol etmez.")

    # ==============================================
    # TAB 2 - CROSS VALIDATION
    # ==============================================

    with tabs[1]:

        st.header("Cross Validation")
        st.caption('Eğitim kümesini fold’lara ayırarak doğrulama performansını ölçer.')
        explain("Cross Validation (Çapraz Doğrulama)", "Bir eğitim algoritması değil, model değerlendirme stratejisidir. Ayrı bir sabit validation kümesi ayırmak zorunda değiliz: eğitim kümesinin bir parçası sırayla validation olur. K-Fold yaklaşık eşit büyüklükte parçalar oluşturur; Stratified K-Fold ayrıca sınıf oranlarını korur. Leave-One-Out her seferinde bir yolcuyu doğrulamaya ayırır. Test kümesi bu işlemlere katılmaz.")

        cv_method = st.radio(
            "Cross Validation yöntemi",
            [
                "K-Fold",
                "Stratified K-Fold",
                "Leave-One-Out"
            ],
            index=1
        )

        n_splits = st.slider(
            "Fold sayısı",
            min_value=2,
            max_value=10,
            value=5
        )

        cv = create_cv(
            method=cv_method,
            n_splits=n_splits
        )

        fold_details = get_fold_details(
            X_train,
            y_train,
            cv
        )

        st.metric(
            "Toplam Fold Sayısı",
            len(fold_details)
        )

        st.dataframe(
            fold_details.round(3),
            use_container_width=True
        )
        st.write(f"**Tablonun anlamı:** {len(X_train)} eğitim yolcusu {len(fold_details)} turda kullanılır. İlk turda {fold_details.iloc[0]['Train Count']:.0f} yolcu ile öğrenilir, {fold_details.iloc[0]['Validation Count']:.0f} yolcu ile doğrulanır. Her turda model sıfırdan eğitilir; aynı yolcu bir turda validation, diğerlerinde train olabilir. Bu tablo henüz model performansı değildir.")

        if cv_method != "Leave-One-Out":

            plot_cv_folds(
                X_train,
                y_train,
                cv
            )
            st.markdown("**Fold grafiği nasıl okunur?** Her yatay satır ayrı bir eğitim turudur. X ekseni eğitim kümesindeki satır konumu (PassengerId değil), yeşil çizgiler eğitim, turuncu çizgiler validation gözlemleridir. Her sütunda bir turuncu işaret bulunması her yolcunun tam bir kez doğrulandığını gösterir. Renkler tahminin doğru veya yanlış olduğunu göstermez.")

            st.subheader(
                "Fold sınıf oranları"
            )

            chart_data = (
                fold_details.set_index("Fold")[
                    [
                        "Train Survival (%)",
                        "Validation Survival (%)"
                    ]
                ]
            )

            st.bar_chart(chart_data)
            rates = fold_details["Validation Survival (%)"]
            st.write(f"**Sınıf oranları grafiği:** Her fold için eğitim ve validation içindeki gerçek hayatta kalma yüzdeleri karşılaştırılır. Validation oranları %{rates.min():.2f} ile %{rates.max():.2f} arasında; fark {rates.max()-rates.min():.2f} yüzde puan. Çubuklar birbirine yakınsa sınıf dağılımı daha tutarlıdır. Bu, yüksek doğruluk garantisi değildir.")

        else:

            st.warning(
                "Leave-One-Out yönteminde her "
                "doğrulama kümesinde bir yolcu "
                f"bulunur. Bu veri için {len(X_train)} ayrı "
                "model eğitimi gerekir."
            )

            st.info(
                "Tek gözlemli doğrulama kümelerinde "
                "ROC-AUC hesaplanamaz. Bu nedenle "
                "LOOCV burada yalnızca bölme "
                "mantığını göstermek için kullanılır."
            )

        st.latex(
            r"CV_{mean}="
            r"\frac{1}{k}"
            r"\sum_{i=1}^{k}Score_i"
        )

        if cv_method != "Leave-One-Out":

            if st.button(
                "Cross Validation çalıştır",
                key="run_cv"
            ):

                pipeline = create_model_pipeline(
                    numerical_features,
                    categorical_features
                )

                with st.spinner(
                    "Modeller eğitiliyor..."
                ):

                    results = evaluate_cv(
                        pipeline,
                        X_train,
                        y_train,
                        cv
                    )

                st.dataframe(
                    results.round(4),
                    use_container_width=True
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Mean Accuracy",
                    f"{results['Validation Accuracy'].mean():.4f}"
                )

                col2.metric(
                    "Std Accuracy",
                    f"{results['Validation Accuracy'].std(ddof=0):.4f}"
                )

                col3.metric(
                    "Mean F1",
                    f"{results['F1'].mean():.4f}"
                )

                st.line_chart(
                    results.set_index("Fold")[
                        [
                            "Train Accuracy",
                            "Validation Accuracy"
                        ]
                    ]
                )
                interpret_cv(results)

    # ==============================================
    # TAB 3 - SAMPLING
    # ==============================================

    with tabs[2]:

        st.header("Imbalanced Data")
        explain("Sampling (Yeniden örnekleme)", "Amaç azınlık sınıfının eğitim sırasında yeterince temsil edilmesini sağlamaktır. None veriyi değiştirmez; Random Oversampling azınlık örneklerini tekrarlar; Random Undersampling çoğunluktan satır çıkarır; SMOTE yakın azınlık örnekleri arasında sentetik örnek üretir; SMOTENC kategorik sütunları ayrıca ele alır. Denge sağlamak tek başına başarı artışı değildir.")

        counts = y_train.value_counts()

        imbalance_ratio = (
            counts.max() / counts.min()
        )

        st.metric(
            "Imbalance Ratio",
            f"{imbalance_ratio:.4f}"
        )

        st.write(f"**Oran ne demek?** Çoğunluk sınıfı {counts.max()} ve azınlık sınıfı {counts.min()} yolcudan oluşuyor. Her bir azınlık örneğine yaklaşık {imbalance_ratio:.2f} çoğunluk örneği düşüyor. Bu oran tek başına sampling zorunluluğu oluşturmaz.")
        st.dataframe(
            class_distribution(y_train)
        )

        sampling_method = st.radio(
            "Sampling yöntemi",
            [
                "None",
                "Random Oversampling",
                "Random Undersampling",
                "SMOTE",
                "SMOTENC"
            ]
        )

        if sampling_method == "SMOTENC":

            preprocessor = (
                create_smotenc_preprocessor(
                    numerical_features,
                    categorical_features
                )
            )

            X_prepared = (
                preprocessor.fit_transform(
                    X_train
                )
            )

            sampler = SMOTENC(
                categorical_features=(
                    categorical_features
                ),
                random_state=42,
                k_neighbors=5
            )

            X_resampled, y_resampled = (
                sampler.fit_resample(
                    X_prepared,
                    y_train
                )
            )

        else:

            preprocessor = create_preprocessor(
                numerical_features,
                categorical_features
            )

            X_prepared = (
                preprocessor.fit_transform(
                    X_train
                )
            )

            sampler = create_sampler(
                sampling_method
            )

            if sampler is not None:

                X_resampled, y_resampled = (
                    sampler.fit_resample(
                        X_prepared,
                        y_train
                    )
                )

            else:

                X_resampled = X_prepared
                y_resampled = y_train.copy()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Before",
            len(y_train)
        )

        col2.metric(
            "After",
            len(y_resampled)
        )

        col3.metric(
            "Difference",
            len(y_resampled) - len(y_train)
        )

        plot_class_distribution(
            y_train,
            y_resampled,
            "Before Sampling",
            "After Sampling"
        )
        before = y_train.value_counts().reindex([0,1], fill_value=0)
        after = pd.Series(y_resampled).value_counts().reindex([0,1], fill_value=0)
        st.markdown(f"**Grafikten ne anlamalıyız?** Sol grafik gerçek eğitim yolcularını, sağ grafik {sampling_method} sonrası eğitim örneklerini gösterir. Sınıf 0: {before[0]} → {after[0]}, sınıf 1: {before[1]} → {after[1]}. Toplam değişim: {len(y_resampled)-len(y_train):+d} örnek. Çubuklar eşitlenirse eğitim dağılımı dengelenmiştir; yeni gerçek yolcular bulunmuş veya model başarısı artmış değildir. İki grafiğin Y ekseni ölçeği farklı olabilir; çubuk üzerindeki sayıları karşılaştırın.")
        st.caption("Before/After/Difference örnek sayılarıdır. Validation ve test dağılımları değiştirilmez.")

        st.subheader("Sampling sonrası dağılım")

        st.dataframe(
            class_distribution(y_resampled)
        )

        if sampling_method == "SMOTE":

            st.latex(
                r"x_{new}="
                r"x_i+\lambda(x_{neighbor}-x_i)"
            )

            st.warning(
                "Standart SMOTE, One-Hot sütunlarında "
                "0 ile 1 arasında kesirli değerler "
                "üretebilir. Karma sayısal ve kategorik "
                "veriler için SMOTENC de incelenmelidir."
            )

        if sampling_method == "SMOTENC":

            st.success(
                "SMOTENC sayısal ve kategorik "
                "özellikleri ayrı şekilde ele alır."
            )

            st.caption(
                "FamilySize ve IsAlone gibi türetilmiş "
                "özelliklerin ilişkileri sentetik "
                "örneklerde yine bozulabilir."
            )

        st.info(
            "Yukarıdaki sampling işlemi yalnızca "
            "görselleştirme amaçlıdır. Cross Validation "
            "için örnekleme her Fold içerisinde "
            "yeniden yapılacaktır."
        )

        if st.button(
            "Sampling yöntemlerini karşılaştır",
            key="compare_sampling"
        ):

            comparison = []

            methods = [
                "None",
                "Random Oversampling",
                "Random Undersampling",
                "SMOTE",
                "SMOTENC"
            ]

            progress = st.progress(0)

            for i, method in enumerate(methods):

                pipeline = create_model_pipeline(
                    numerical_features,
                    categorical_features,
                    sampling_method=method
                )

                results = evaluate_cv(
                    pipeline,
                    X_train,
                    y_train,
                    create_cv(
                        "Stratified K-Fold",
                        5
                    )
                )

                comparison.append({
                    "Method": method,
                    "Accuracy": (
                        results[
                            "Validation Accuracy"
                        ].mean()
                    ),
                    "Precision": (
                        results["Precision"].mean()
                    ),
                    "Recall": (
                        results["Recall"].mean()
                    ),
                    "F1": (
                        results["F1"].mean()
                    ),
                    "ROC-AUC": (
                        results["ROC-AUC"].mean()
                    )
                })

                progress.progress(
                    (i + 1) / len(methods)
                )

            comparison_df = pd.DataFrame(
                comparison
            )

            st.dataframe(
                comparison_df.round(4),
                use_container_width=True
            )

            st.bar_chart(
                comparison_df.set_index("Method")
            )
            interpret_comparison(comparison_df, "Sampling")

    # ==============================================
    # TAB 4 - PIPELINE
    # ==============================================

    with tabs[3]:

        st.header("Pipeline ve ColumnTransformer")
        explain("Pipeline ve ColumnTransformer", "Pipeline işlemleri doğru sırada birleştirir. ColumnTransformer sayısal ve kategorik sütunlara farklı işlemler uygular. Sayısal eksikler medyanla doldurulur ve StandardScaler ile ölçeklenir; kategorik eksikler en sık değerle doldurulur ve One-Hot ile sayısallaştırılır. Öğrenilen dönüşümler validation/test üzerinde yeniden fit edilmez.")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Numerical Features")

            st.write(numerical_features)

            st.code(
                "Median Imputation\n"
                "        ↓\n"
                "StandardScaler",
                language="text"
            )

        with col2:

            st.subheader("Categorical Features")

            st.write(categorical_features)

            st.code(
                "Most Frequent Imputation\n"
                "        ↓\n"
                "OneHotEncoder",
                language="text"
            )

        preprocessor = create_preprocessor(
            numerical_features,
            categorical_features
        )

        # Sadece egitim verisinden ogren.
        X_train_processed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        processed_df = pd.DataFrame(
            X_train_processed,
            columns=feature_names,
            index=X_train.index
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Raw Features",
            X_train.shape[1]
        )

        col2.metric(
            "Processed Features",
            processed_df.shape[1]
        )

        col3.metric(
            "Missing Values",
            int(
                processed_df
                .isna()
                .sum()
                .sum()
            )
        )

        st.subheader(
            "Dönüştürülmüş eğitim verisi"
        )

        st.dataframe(
            processed_df.head(20),
            use_container_width=True
        )

        st.write(f"**Tablodan ne anlamalıyız?** {X_train.shape[1]} ham girdi sütunu, dönüşümden sonra {processed_df.shape[1]} sayısal sütuna dönüştü. One-Hot bir kategoriyi birden fazla 0/1 sütununa ayırabilir. StandardScaler sonucu negatif değerler normaldir: ortalamanın altındaki değerleri ifade eder. Kalan eksik hücre sayısı {int(processed_df.isna().sum().sum())}. Bu tablo tahmin değil, modele verilecek girdidir.")
        st.subheader(
            "Pipeline yapısı"
        )

        pipeline = create_model_pipeline(
            numerical_features,
            categorical_features
        )

        st.code(
            str(pipeline),
            language="python"
        )

        st.success(
            "Cross Validation sırasında Pipeline "
            "her Fold için yeniden fit edilir."
        )

    # ==============================================
    # TAB 5 - FEATURE SELECTION AND PCA
    # ==============================================

    with tabs[4]:

        st.header(
            "RFE ve PCA ile Eğitim Hazırlığı"
        )
        explain("RFE ve PCA", "RFE (Recursive Feature Elimination) model katsayılarına göre özellikleri aşamalı eler ve mevcut sütunlardan seçim yapar. PCA (Principal Component Analysis) mevcut sütunları yeni doğrusal bileşenlere dönüştürür. %95 açıklanan varyans, girdi değişkenliğinin korunma hedefidir; %95 model doğruluğu değildir. None hiçbir azaltma yapmayan karşılaştırma temelidir.")

        selection_method = st.radio(
            "Özellik seçimi yöntemi",
            [
                "None",
                "RFE",
                "PCA"
            ]
        )

        n_features = st.slider(
            "RFE ile seçilecek özellik sayısı",
            min_value=1,
            max_value=10,
            value=5
        )

        if selection_method == "RFE":

            st.code(
                "Train Fold\n"
                "    ↓\n"
                "Preprocessing.fit_transform()\n"
                "    ↓\n"
                "RFE.fit_transform()\n"
                "    ↓\n"
                "Model.fit()",
                language="text"
            )

            st.info(
                "Her Fold farklı özellikler "
                "seçebilir. Validation verisi "
                "özellik seçiminde kullanılmaz."
            )

        elif selection_method == "PCA":

            st.latex(
                r"Z=X_cW"
            )

            st.info(
                "PCA yalnızca ilgili Train Fold "
                "üzerinden bileşenleri öğrenir. "
                "Hedef varyans oranı %95'tir."
            )

        if st.button(
            "Seçilen yöntemi değerlendir",
            key="evaluate_selection"
        ):

            pipeline = create_model_pipeline(
                numerical_features,
                categorical_features,
                selection_method=selection_method,
                n_features=n_features
            )

            with st.spinner(
                "Cross Validation çalışıyor..."
            ):

                results = evaluate_cv(
                    pipeline,
                    X_train,
                    y_train,
                    create_cv(
                        "Stratified K-Fold",
                        5
                    )
                )

            st.dataframe(
                results.round(4),
                use_container_width=True
            )

            st.metric(
                "Mean Validation Accuracy",
                f"{results['Validation Accuracy'].mean():.4f}"
            )
            interpret_cv(results)

            # CV sonrasinda yalnizca tum Train
            # verisine fit ederek secimi incele.
            pipeline.fit(
                X_train,
                y_train
            )

            if selection_method == "RFE":

                preprocessor = (
                    pipeline.named_steps[
                        "preprocessor"
                    ]
                )

                selector = (
                    pipeline.named_steps[
                        "selection"
                    ]
                )

                names = (
                    preprocessor
                    .get_feature_names_out()
                )

                selection_df = pd.DataFrame({
                    "Feature": names,
                    "Selected": selector.support_,
                    "Ranking": selector.ranking_
                })

                st.subheader(
                    "Tüm Train verisinde "
                    "seçilen özellikler"
                )

                st.dataframe(
                    selection_df.sort_values(
                        "Ranking"
                    ),
                    use_container_width=True
                )
                chosen = selection_df.loc[selection_df["Selected"], "Feature"].tolist()
                st.write(f"**Tablonun anlamı:** {len(names)} işlenmiş sütundan {len(chosen)} tanesi seçildi. Selected=True ve Ranking=1 seçilen sütunları gösterir. Seçilenler: {', '.join(chosen)}. Bu liste tüm Train üzerinde yapılan son fit'e aittir; CV fold'larında farklı seçimler olabilir. Elenen sütunların her model için gereksiz olduğu sonucuna varamayız.")

            elif selection_method == "PCA":

                pca = pipeline.named_steps["pca"]

                variance_df = pd.DataFrame({
                    "Component": [
                        f"PC{i + 1}"
                        for i in range(
                            pca.n_components_
                        )
                    ],
                    "Explained Variance": (
                        pca.explained_variance_ratio_
                    ),
                    "Cumulative Variance": (
                        np.cumsum(
                            pca.explained_variance_ratio_
                        )
                    )
                })

                st.metric(
                    "Component Count",
                    pca.n_components_
                )

                st.metric(
                    "Explained Variance",
                    f"%{pca.explained_variance_ratio_.sum() * 100:.2f}"
                )

                st.dataframe(
                    variance_df.round(4)
                )

                st.bar_chart(
                    variance_df.set_index(
                        "Component"
                    )["Explained Variance"]
                )
                st.write(f"**PCA grafiği nasıl okunur?** X eksenindeki PC1, PC2 vb. yeni bileşenlerdir; Y ekseni her bileşenin açıkladığı varyans oranıdır (0.20 = %20). İlk bileşen tek başına %{100*pca.explained_variance_ratio_[0]:.2f} açıklıyor. Toplam {pca.n_components_} bileşen birlikte %{100*pca.explained_variance_ratio_.sum():.2f} varyansı koruyor. Cumulative Variance sütunu birikimli toplamdır. Bu oran hedefi tahmin etme başarısı değildir; F1 ve accuracy ile ayrıca değerlendirilir.")

        if st.button(
            "None - RFE - PCA karşılaştır",
            key="compare_selection"
        ):

            comparison = []

            for method in [
                "None",
                "RFE",
                "PCA"
            ]:

                pipeline = create_model_pipeline(
                    numerical_features,
                    categorical_features,
                    selection_method=method,
                    n_features=n_features
                )

                results = evaluate_cv(
                    pipeline,
                    X_train,
                    y_train,
                    create_cv(
                        "Stratified K-Fold",
                        5
                    )
                )

                comparison.append({
                    "Method": method,
                    "Accuracy": (
                        results[
                            "Validation Accuracy"
                        ].mean()
                    ),
                    "F1": (
                        results["F1"].mean()
                    ),
                    "ROC-AUC": (
                        results["ROC-AUC"].mean()
                    )
                })

            comparison_df = pd.DataFrame(
                comparison
            )

            st.dataframe(
                comparison_df.round(4)
            )

            st.bar_chart(
                comparison_df.set_index("Method")
            )
            interpret_comparison(comparison_df, "Özellik azaltma")

    # ==============================================
    # TAB 6 - DATA LEAKAGE
    # ==============================================

    with tabs[5]:

        st.header("Data Leakage Laboratuvarı")
        explain("Data Leakage (Veri sızıntısı)", "Model geliştirilirken normalde bilinmemesi gereken validation/test bilgilerinin öğrenme sürecine girmesidir. Bu örnekte model eğitilmese bile test yaşlarının ortalamayı etkilemesi sızıntıdır. Örnek yaşlar sentetiktir; Titanic yolcularından alınmamıştır.")

        st.subheader(
            "Yanlış ve doğru imputation"
        )

        demo_train = pd.DataFrame({
            "Age": [
                20,
                30,
                np.nan,
                40
            ]
        })

        demo_test = pd.DataFrame({
            "Age": [
                80,
                100
            ]
        })

        combined = pd.concat(
            [demo_train, demo_test],
            ignore_index=True
        )

        wrong_mean = (
            combined["Age"].mean()
        )

        correct_mean = (
            demo_train["Age"].mean()
        )

        col1, col2 = st.columns(2)

        with col1:

            st.error(
                "Yanlış: Train + Test üzerinden "
                "ortalama hesaplama"
            )

            st.dataframe(combined)

            st.metric(
                "Mean",
                wrong_mean
            )

            st.dataframe(
                demo_train.fillna(
                    wrong_mean
                )
            )

        with col2:

            st.success(
                "Doğru: Yalnızca Train "
                "üzerinden ortalama hesaplama"
            )

            st.dataframe(demo_train)

            st.metric(
                "Mean",
                correct_mean
            )

            st.dataframe(
                demo_train.fillna(
                    correct_mean
                )
            )
        st.write(f"**İki tablodan ne anlamalıyız?** Test yaşları dahil edilirse eksik eğitim yaşı {wrong_mean:.0f} ile, yalnızca eğitim kullanılırsa {correct_mean:.0f} ile doldurulur. Fark {wrong_mean-correct_mean:.0f} yıldır. Test bilgisi eğitim girdisini değiştirmiştir. Burada ortalama yalnızca öğretici örnektir; gerçek pipeline medyan kullanır.")

        st.subheader(
            "Leakage oluşturan işlemler"
        )

        leakage_table = pd.DataFrame({
            "Method": [
                "Imputation",
                "StandardScaler",
                "OneHotEncoder",
                "RFE",
                "PCA",
                "SMOTE",
                "Model"
            ],
            "Train Fold": [
                "fit_transform",
                "fit_transform",
                "fit_transform",
                "fit_transform",
                "fit_transform",
                "fit_resample",
                "fit"
            ],
            "Validation / Test": [
                "transform",
                "transform",
                "transform",
                "transform",
                "transform",
                "Uygulanmaz",
                "predict"
            ]
        })

        st.dataframe(
            leakage_table,
            use_container_width=True
        )
        st.markdown("**fit / transform farkı:** fit parametreleri öğrenir; transform önceden öğrenilen parametreleri uygular. fit_transform ikisini birlikte yapar. fit_resample yalnızca eğitim fold'unda örnek üretir veya çıkarır. predict öğrenilmiş modelle tahmin yapar. Validation etiketleri yalnızca skor hesaplamak için kullanılır.")

        st.subheader(
            "Doğru eğitim sıralaması"
        )

        st.code(
            "Raw Data\n"
            "    ↓\n"
            "Train-Test Split\n"
            "    ↓\n"
            "Train Data\n"
            "    ↓\n"
            "Cross Validation\n"
            "    ↓\n"
            "Fold Train → Preprocessing.fit()\n"
            "    ↓\n"
            "Sampling.fit_resample()\n"
            "    ↓\n"
            "Feature Selection.fit()\n"
            "    ↓\n"
            "Model.fit()\n"
            "    ↓\n"
            "Validation Evaluation\n"
            "    ↓\n"
            "Model Selection\n"
            "    ↓\n"
            "Refit on Full Train\n"
            "    ↓\n"
            "Final Test Evaluation",
            language="text"
        )

    # ==============================================
    # TAB 7 - SUMMARY
    # ==============================================

    with tabs[6]:

        st.header("Hafta 08 - Genel Özet")

        summary = pd.DataFrame({
            "Method": [
                "Train-Test Split",
                "Stratified Split",
                "K-Fold",
                "Stratified K-Fold",
                "Leave-One-Out",
                "Random Oversampling",
                "Random Undersampling",
                "SMOTE",
                "SMOTENC",
                "Pipeline",
                "ColumnTransformer",
                "RFE",
                "PCA"
            ],
            "Purpose": [
                "Bağımsız test verisi ayırma",
                "Sınıf oranlarını koruma",
                "Model doğrulama",
                "Sınıf oranlı doğrulama",
                "Tek gözlemli doğrulama",
                "Azınlık sınıfını çoğaltma",
                "Çoğunluk sınıfını azaltma",
                "Sentetik örnek üretme",
                "Karma veri için sentetik örnek",
                "Güvenli işlem zinciri",
                "Sütun bazlı dönüşüm",
                "Özellik seçimi",
                "Boyut indirgeme"
            ],
            "Project Decision": [
                "Kullanıldı",
                "Varsayılan yöntem",
                "Karşılaştırma",
                "Varsayılan CV",
                "Eğitim amaçlı",
                "Deneysel",
                "Deneysel",
                "Deneysel",
                "Deneysel",
                "Kullanıldı",
                "Kullanıldı",
                "Deneysel",
                "Deneysel"
            ]
        })

        st.dataframe(
            summary,
            use_container_width=True
        )
        st.markdown("**Bu haftadan çıkarılacak karar:** Önce bağımsız test ayrılır, ardından eğitim kümesinde Stratified K-Fold ile yöntemler karşılaştırılır. Sampling, RFE ve PCA ancak doğrulama sonuçları desteklerse tercih edilir. Bu sayfadaki deneyler Logistic Regression ile eğitim amaçlıdır; nihai akademik model sonuçlarıyla aynı olmak zorunda değildir.")

        st.success(
            "Hafta 08 tamamlandı. "
            "Veri hazırlama ve doğrulama "
            "altyapımız hazır."
        )

        st.info(
            "Nihai model, özellik seçimi ve "
            "sampling kararları henüz verilmedi. "
            "Test verisi model başarısını ölçmek "
            "için kullanılmadı."
        )

        st.subheader(
            "Sıradaki Hafta"
        )

        st.markdown("""
        **Hafta 09 - Gradient Descent**

        - Linear Regression
        - Loss Function
        - SSE ve MSE
        - Türev
        - Kısmi türev
        - Gradient
        - Learning Rate
        - Batch Gradient Descent
        - Stochastic Gradient Descent
        - Mini-Batch Gradient Descent
        """)
