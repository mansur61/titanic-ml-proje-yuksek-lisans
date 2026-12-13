"""
HAFTA 10 — MODEL EĞİTİMİ VE SINIFLANDIRMA

AMAÇ:
    Titanic yolcularının hayatta kalma durumunu
    tahmin eden sınıflandırma modellerini eğitmek.

NEDEN BU HAFTAYI YAPIYORUZ?
    1. Baseline model oluşturarak referans belirlemek.
    2. Farklı sınıflandırma algoritmalarını karşılaştırmak.
    3. Feature Engineering etkisini ölçmek.
    4. StandardScaler etkisini ölçmek.
    5. Log Transformation etkisini ölçmek.
    6. Class Weight etkisini incelemek.
    7. L1 ve L2 Regularization karşılaştırmak.
    8. Learning Rate etkisini SGDClassifier ile ölçmek.
    9. GridSearchCV ile hiperparametre seçmek.

VERİ GÜVENLİĞİ:
    - Bağımsız Test kümesi kullanılmaz.
    - Stratified K-Fold yalnızca Train üzerinde çalışır.
    - Ön işleme yöntemleri Pipeline içerisindedir.
    - Her Fold için ayrı fit işlemi yapılır.

DEĞERLENDİRME:
    Accuracy, Precision, Recall, F1,
    ROC-AUC ve Log Loss.

MODEL SEÇİMİ:
    Birincil seçim metriği F1 Score'dur.
    Diğer metrikler de ayrıca raporlanır.

AKADEMİK RAPOR:
    Deney sonuçları outputs/week10 klasörüne kaydedilir.
    Hafta 13'te performans katkı analizi yapılacaktır.

NOT:
    Buradaki deneyler Validation sonuçlarıdır.
    Nihai bağımsız Test performansı değildir.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)

from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier

from sklearn.linear_model import (
    LogisticRegression,
    SGDClassifier
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from src.week04_transformations import split_data


# =====================================================
# 1. PROJE AYARLARI
# =====================================================

RANDOM_STATE = 42

N_SPLITS = 5

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs" / "week10"

BASE_NUMERIC = [
    "Age",
    "Fare",
    "SibSp",
    "Parch",
    "Pclass"
]

BASE_CATEGORICAL = [
    "Sex",
    "Embarked"
]


# Aynı Fold'ları kullanmak, deneylerin
# karşılaştırılabilir olmasını sağlar.

def create_cv():

    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


SCORING = {
    "accuracy": "accuracy",

    "precision": make_scorer(
        precision_score,
        zero_division=0
    ),

    "recall": make_scorer(
        recall_score,
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        zero_division=0
    ),

    "roc_auc": "roc_auc",

    "log_loss": "neg_log_loss"
}


# =====================================================
# 2. FEATURE ENGINEERING
# =====================================================

class TitanicFeatureEngineer(
    BaseEstimator,
    TransformerMixin
):
    """
    NEDEN FEATURE ENGINEERING?

    FamilySize:
        Yolcunun ailesiyle seyahat edip etmediğine
        ilişkin ek bilgi sağlar.

    IsAlone:
        Tek başına seyahat edenleri temsil eder.

    Title:
        İsim içerisindeki Mr, Mrs, Miss, Master
        gibi unvanlardan yeni özellik oluşturur.

    HasCabin:
        Kabin bilgisinin mevcut olup olmadığını
        temsil eder.

    Bu özellikler Survived sütununu kullanmadan
    oluşturulur. Tahmin sırasında da üretilebilir.
    """

    def __init__(self, enabled=True):

        self.enabled = enabled

    def fit(self, X, y=None):

        # Burada veri setinden öğrenilen
        # istatistiksel bir parametre yoktur.

        return self

    def transform(self, X):

        result = X.copy()

        if not self.enabled:
            return result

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
        )

        result["Title"] = (
            result["Title"]
            .replace({
                "Mlle": "Miss",
                "Ms": "Miss",
                "Mme": "Mrs"
            })
        )

        common_titles = [
            "Mr",
            "Mrs",
            "Miss",
            "Master"
        ]

        result["Title"] = (
            result["Title"]
            .where(
                result["Title"].isin(
                    common_titles
                ),
                "Rare"
            )
        )

        result["HasCabin"] = (
            result["Cabin"].notna()
        ).astype(int)

        return result


# =====================================================
# 3. VERİ ÖN İŞLEME PIPELINE
# =====================================================

def create_preprocessor(
    use_scaling=True,
    use_log=False,
    use_features=False,
    age_strategy="median"
):
    """
    NEDEN COLUMNTRANSFORMER?

    Sayısal ve kategorik sütunların farklı
    veri hazırlama ihtiyaçları vardır.

    Age:
        Eksik değerler median veya mean ile doldurulur.

    Fare:
        Sağa çarpık dağılım nedeniyle Log1p
        deneysel olarak uygulanabilir.

    Kategorik sütunlar:
        Yapay sıralama oluşturmamak için
        OneHotEncoder kullanılır.

    Scaling:
        Logistic Regression, SGD, KNN ve SVM
        için optimizasyon veya uzaklık hesabını
        daha dengeli hale getirebilir.

    Tree modellerinde scaling zorunlu değildir.
    """

    numeric_columns = [
        "SibSp",
        "Parch",
        "Pclass"
    ]

    categorical_columns = (
        BASE_CATEGORICAL.copy()
    )

    if use_features:

        # FamilySize, SibSp ve Parch'ın
        # doğrusal birleşimidir.
        # Tam doğrusal bağımlılığı azaltmak
        # için bunların yerine FamilySize kullanıyoruz.

        numeric_columns = [
            "Pclass",
            "FamilySize",
            "IsAlone",
            "HasCabin"
        ]

        categorical_columns.append("Title")

    age_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy=age_strategy
            )
        )
    ]

    numeric_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )
    ]

    fare_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )
    ]

    if use_log:

        fare_steps.append(
            (
                "log",
                FunctionTransformer(
                    np.log1p,
                    feature_names_out="one-to-one"
                )
            )
        )

    if use_scaling:

        age_steps.append(
            ("scaler", StandardScaler())
        )

        numeric_steps.append(
            ("scaler", StandardScaler())
        )

        fare_steps.append(
            ("scaler", StandardScaler())
        )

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
            "age",
            Pipeline(age_steps),
            ["Age"]
        ),
        (
            "fare",
            Pipeline(fare_steps),
            ["Fare"]
        ),
        (
            "numeric",
            Pipeline(numeric_steps),
            numeric_columns
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_columns
        )
    ])

    return preprocessor


def create_pipeline(
    model,
    use_scaling=True,
    use_log=False,
    use_features=False,
    age_strategy="median"
):
    """
    NEDEN PIPELINE?

    Ön işleme ve model eğitiminin her Fold
    içerisinde birlikte yapılmasını sağlar.

    Böylece Validation verisinden öğrenilen
    ortalama, median veya scaling değerleri
    eğitim aşamasına sızmaz.
    """

    return Pipeline([
        (
            "features",
            TitanicFeatureEngineer(
                enabled=use_features
            )
        ),
        (
            "preprocessor",
            create_preprocessor(
                use_scaling=use_scaling,
                use_log=use_log,
                use_features=use_features,
                age_strategy=age_strategy
            )
        ),
        (
            "model",
            model
        )
    ])


# =====================================================
# 4. MODEL TANIMLARI
# =====================================================

def create_models():
    """
    Her algoritmayı aynı veri ve CV bölmeleriyle
    karşılaştırmak için model tanımları oluşturulur.

    Scaling ihtiyacı algoritmaya göre belirlenir.
    """

    return {
        "DummyClassifier": {
            "model": DummyClassifier(
                strategy="most_frequent"
            ),
            "scaling": False
        },

        "Logistic Regression": {
            "model": LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                random_state=RANDOM_STATE
            ),
            "scaling": True
        },

        "KNN": {
            "model": KNeighborsClassifier(
                n_neighbors=5
            ),
            "scaling": True
        },

        "Decision Tree": {
            "model": DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=5,
                random_state=RANDOM_STATE
            ),
            "scaling": False
        },

        "Random Forest": {
            "model": RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=1
            ),
            "scaling": False
        },

        "SVM": {
            "model": SVC(
                kernel="rbf",
                probability=True,
                random_state=RANDOM_STATE
            ),
            "scaling": True
        },

        "SGDClassifier": {
            "model": SGDClassifier(
                loss="log_loss",
                learning_rate="constant",
                eta0=0.01,
                max_iter=1000,
                tol=None,
                random_state=RANDOM_STATE
            ),
            "scaling": True
        }
    }


# =====================================================
# 5. TRAIN VERİSİNİ AL
# =====================================================

def get_training_data(df):
    """
    Hafta 04'te oluşturulan aynı Train-Test
    bölmesini kullanıyoruz.

    Bağımsız Test kümesi bu hafta kullanılmaz.
    """

    train, _ = split_data(df)

    X = train.drop(columns=["Survived"])

    y = train["Survived"]

    return X, y


# =====================================================
# 6. CROSS VALIDATION
# =====================================================

def evaluate_pipeline(
    pipeline,
    X,
    y,
    experiment_name
):
    """
    NEDEN CROSS_VALIDATE?

    Tek bir eğitim sonucu yerine 5 farklı
    Validation sonucunu ölçmek istiyoruz.

    Ortalama:
        Modelin genel CV performansı.

    Standart sapma:
        Fold'lar arasındaki performans değişkenliği.

    Log Loss sklearn tarafından negatif döndürülür.
    Raporlama sırasında tekrar pozitif yapılır.
    """

    results = cross_validate(
        estimator=pipeline,
        X=X,
        y=y,
        cv=create_cv(),
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise"
    )

    summary = {
        "Experiment": experiment_name
    }

    fold_records = []

    for metric in SCORING:

        values = results[
            f"test_{metric}"
        ]

        if metric == "log_loss":
            values = -values

        summary[f"{metric}_mean"] = (
            values.mean()
        )

        summary[f"{metric}_std"] = (
            values.std()
        )

    summary["train_f1_mean"] = (
        results["train_f1"].mean()
    )

    summary["fit_time_mean"] = (
        results["fit_time"].mean()
    )

    summary["f1_gap"] = (
        summary["train_f1_mean"]
        - summary["f1_mean"]
    )

    for fold in range(N_SPLITS):

        record = {
            "Experiment": experiment_name,
            "Fold": fold + 1
        }

        for metric in SCORING:

            value = results[
                f"test_{metric}"
            ][fold]

            if metric == "log_loss":
                value = -value

            record[metric] = value

        fold_records.append(record)

    return (
        summary,
        pd.DataFrame(fold_records)
    )


# =====================================================
# 7. AKADEMİK RAPOR İÇİN SONUÇ KAYDET
# =====================================================

def save_results(
    summary_df,
    folds_df,
    filename
):
    """
    NEDEN SONUÇLARI CSV OLARAK KAYDEDİYORUZ?

    Hafta 13'te deneyleri yeniden çalıştırmadan
    akademik rapor ve grafik oluşturabilmek için.

    Hem ortalama sonuçları hem Fold bazlı
    sonuçları saklıyoruz.

    Aynı deney yeniden çalıştırılırsa ilgili
    CSV dosyasının üzerine yazılır.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_df.to_csv(
        OUTPUT_DIR / f"{filename}_summary.csv",
        index=False
    )

    folds_df.to_csv(
        OUTPUT_DIR / f"{filename}_folds.csv",
        index=False
    )


def render_metric_guide():
    st.markdown("**Sonuç tablosundaki sütunların anlamı**")
    st.caption("CV = Cross Validation (Çapraz Doğrulama). Her model 5 kez farklı eğitim/doğrulama bölümleriyle eğitilir. mean = ortalama, std = standart sapma.")
    with st.expander("Metrikler ve tablo sütunları — açıklamalar"):
        st.table(pd.DataFrame([
            ("Experiment", "Deney veya model adı"),
            ("accuracy_mean", "Doğru tahmin oranının 5 fold ortalaması"),
            ("precision_mean", "Yaşadı tahminlerinin gerçekten yaşayanlara ait olma oranının fold ortalaması"),
            ("recall_mean", "Gerçekten yaşayanların doğru bulunma oranının fold ortalaması"),
            ("f1_mean", "Precision ve recall harmonik ortalamasının 5 fold ortalaması; ana seçim ölçütümüz"),
            ("roc_auc_mean", "Yaşayanları ölenlerden ayırma/sıralama başarısının ortalaması"),
            ("log_loss_mean", "Olasılık tahminlerinin ortalama kaybı; düşük olması tercih edilir"),
            ("*_std", "İlgili skorun fold'lar arasındaki standart sapması; düşük değer daha az değişkenlik gösterir"),
            ("train_f1_mean", "Fold eğitim verilerindeki F1 ortalaması"),
            ("f1_gap", "Eğitim F1 ortalaması eksi doğrulama F1 ortalaması; büyük pozitif fark aşırı öğrenme işareti olabilir"),
            ("fit_time_mean", "Ortalama pipeline eğitim süresi (saniye)"),
            ("*_delta_pp", "Referans deneye göre yüzde puan farkı"),
            ("penalty / C", "Düzenlileştirme türü / ters düzenlileştirme gücü"),
            ("learning_rate / epochs", "Öğrenme hızı / eğitim verisini işleme tekrar sayısı")
        ], columns=["Sütun", "Anlamı"]))
        st.caption("Örnek (temsili): Fold F1 değerleri 0.70, 0.75, 0.80, 0.75, 0.80 ise f1_mean = 0.76. Bu, %76 accuracy demek değildir. F1 = 2 × Precision × Recall / (Precision + Recall).")


def display_results(
    results,
    fold_results,
    filename,
    baseline_name=None
):

    summary_df = pd.DataFrame(results)

    folds_df = pd.concat(
        fold_results,
        ignore_index=True
    )

    if baseline_name is not None:

        baseline = summary_df.loc[
            summary_df["Experiment"]
            == baseline_name
        ]

        if not baseline.empty:

            for metric in [
                "accuracy",
                "f1",
                "roc_auc"
            ]:

                baseline_score = (
                    baseline.iloc[0][
                        f"{metric}_mean"
                    ]
                )

                # Yüzde puan cinsinden değişim.

                summary_df[
                    f"{metric}_delta_pp"
                ] = (
                    summary_df[
                        f"{metric}_mean"
                    ] - baseline_score
                ) * 100

    summary_df = summary_df.sort_values(
        "f1_mean",
        ascending=False
    )

    best = summary_df.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "En Yüksek CV F1",
        f"{best['f1_mean']:.4f}"
    )

    c2.metric(
        "CV Accuracy",
        f"{best['accuracy_mean']:.4f}"
    )

    c3.metric(
        "CV ROC-AUC",
        f"{best['roc_auc_mean']:.4f}"
    )

    st.write(
        "En başarılı deney:",
        best["Experiment"]
    )
    render_metric_guide()
    st.markdown("**Sonuç tablosunu nasıl okuyacağız?** `mean` beş doğrulama fold'unun aritmetik ortalaması, `std` skorların standart sapmasıdır. Örneğin 0,80 accuracy_mean, ortalama %80 doğru sınıflandırma demektir; bağımsız test sonucu değildir.")


    st.dataframe(
        summary_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        summary_df.set_index("Experiment")[
            [
                "accuracy_mean",
                "f1_mean",
                "roc_auc_mean"
            ]
        ]
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X deney, Y ortalama CV skoru (0–1). Accuracy genel doğruluk, F1 precision/recall dengesi, ROC-AUC sıralama başarısıdır. F1 ölçütüne göre en yüksek deney {best['Experiment']} ({best['f1_mean']:.4f}). Küçük farklar kesin üstünlük değildir; bağımsız test sonucu da değildir.")

    if "f1_delta_pp" in summary_df:

        st.subheader(
            "Baseline'a Göre F1 Değişimi"
        )

        st.bar_chart(
            summary_df.set_index(
                "Experiment"
            )["f1_delta_pp"]
        )
        st.markdown("**Grafik nasıl yorumlanır?**")
        st.info("X deney, Y referansa göre F1 farkı (yüzde puan). Sıfır referansla eşit, pozitif iyileşme, negatif düşüş demektir. Örneğin 0.73 → 0.77, +4 yüzde puandır; %4 göreli artış değildir.")

    st.subheader("Fold Bazlı Sonuçlar")

    st.dataframe(
        folds_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    save_results(
        summary_df,
        folds_df,
        filename
    )

    st.success(
        f"Deney sonuçları kaydedildi: "
        f"{OUTPUT_DIR}"
    )

    st.download_button(
        "Deney Sonuçlarını CSV İndir",
        data=summary_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=f"{filename}.csv",
        mime="text/csv",
        key=f"download_{filename}"
    )


# =====================================================
# 8. ALGORİTMA KARŞILAŞTIRMASI
# =====================================================

def render_model_comparison(df):

    st.subheader("Algoritma Karşılaştırması")
    st.markdown('**Model kısaltmaları:** LR = Logistic Regression (Lojistik Regresyon), RF = Random Forest (Rastgele Orman), KNN = K-Nearest Neighbors (K En Yakın Komşu), SVM = Support Vector Machine (Destek Vektör Makinesi), DT = Decision Tree (Karar Ağacı), SGD = Stochastic Gradient Descent (Stokastik Gradyan İnişi). DummyClassifier çoğunluk sınıfını tahmin eden referanstır.')


    st.info(
        "Bütün modeller aynı Stratified K-Fold "
        "bölmeleri üzerinde değerlendirilir. "
        "Scaling ihtiyacı algoritmaya göre belirlenir."
    )

    models = create_models()

    selected_models = st.multiselect(
        "Karşılaştırılacak Modeller",
        list(models.keys()),
        default=list(models.keys())
    )

    if not selected_models:

        st.warning("En az bir model seç.")
        return

    if not st.button("Modelleri Karşılaştır"):
        return

    X, y = get_training_data(df)

    results = []
    fold_results = []

    progress = st.progress(0)

    for index, name in enumerate(
        selected_models
    ):

        config = models[name]

        pipeline = create_pipeline(
            model=config["model"],
            use_scaling=config["scaling"],
            use_log=False,
            use_features=False
        )

        summary, folds = evaluate_pipeline(
            pipeline,
            X,
            y,
            name
        )

        results.append(summary)
        fold_results.append(folds)

        progress.progress(
            (index + 1)
            / len(selected_models)
        )

    display_results(
        results,
        fold_results,
        "model_comparison",
        baseline_name="DummyClassifier"
    )


# =====================================================
# 9. VERİ HAZIRLAMA KATKI ANALİZİ
# =====================================================

def render_preprocessing_experiments(df):
    """
    NEDEN KONTROLLÜ DENEY?

    Bir yöntemin performansa katkısını anlamak
    için diğer koşulları mümkün olduğunca
    sabit tutmak gerekir.

    Burada bütün deneylerde Logistic Regression
    kullanılır.

    Baseline'a göre tek bir yöntem değiştirilir.
    Son deneyde yöntemler birlikte uygulanır.
    """

    st.subheader(
        "Veri Hazırlama Performans Deneyleri"
    )
    st.markdown('**Baseline LR:** Referans Logistic Regression modelidir. Bu ekranda median doldurma ve One-Hot Encoding kullanılır, scaling kapalıdır. Diğer deneylerde yöntemler değiştirilerek katkıları ölçülür. Ayrı Akademik Performans Deneyleri ekranının baseline ayarları farklı olabilir.')


    st.markdown("""
    - Baseline: Median Imputation ve One-Hot Encoding
    - Scaling: StandardScaler katkısı
    - Log: Fare dağılım dönüşümü
    - Feature Engineering: Yeni özelliklerin katkısı
    - Class Weight: Sınıf dengesizliği etkisi
    - Mean Imputation: Median ile karşılaştırma

    Sonuçlar aynı Validation Fold'ları üzerinde
    ölçülecektir.
    """)

    experiments = [
        {
            "name": "Baseline LR",
            "scaling": False,
            "log": False,
            "features": False,
            "class_weight": None,
            "age_strategy": "median"
        },
        {
            "name": "StandardScaler",
            "scaling": True,
            "log": False,
            "features": False,
            "class_weight": None,
            "age_strategy": "median"
        },
        {
            "name": "Log Transformation",
            "scaling": False,
            "log": True,
            "features": False,
            "class_weight": None,
            "age_strategy": "median"
        },
        {
            "name": "Feature Engineering",
            "scaling": False,
            "log": False,
            "features": True,
            "class_weight": None,
            "age_strategy": "median"
        },
        {
            "name": "Class Weight",
            "scaling": False,
            "log": False,
            "features": False,
            "class_weight": "balanced",
            "age_strategy": "median"
        },
        {
            "name": "Mean Imputation",
            "scaling": False,
            "log": False,
            "features": False,
            "class_weight": None,
            "age_strategy": "mean"
        },
        {
            "name": "Combined Methods",
            "scaling": True,
            "log": True,
            "features": True,
            "class_weight": None,
            "age_strategy": "median"
        }
    ]

    if not st.button(
        "Performans Deneylerini Başlat"
    ):
        return

    X, y = get_training_data(df)

    results = []
    fold_results = []

    for experiment in experiments:

        model = LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            class_weight=experiment[
                "class_weight"
            ],
            random_state=RANDOM_STATE
        )

        pipeline = create_pipeline(
            model=model,
            use_scaling=experiment["scaling"],
            use_log=experiment["log"],
            use_features=experiment["features"],
            age_strategy=experiment[
                "age_strategy"
            ]
        )

        summary, folds = evaluate_pipeline(
            pipeline,
            X,
            y,
            experiment["name"]
        )

        results.append(summary)
        fold_results.append(folds)

    display_results(
        results,
        fold_results,
        "preprocessing_experiments",
        baseline_name="Baseline LR"
    )


# =====================================================
# 10. LEARNING RATE DENEYLERİ
# =====================================================

def render_learning_rate_experiments(df):
    """
    NEDEN SGDCLASSIFIER?

    LogisticRegression sınıfının lbfgs solver'ında
    doğrudan Learning Rate parametresi yoktur.

    SGDClassifier ile log_loss kullanarak
    Learning Rate etkisini kontrollü biçimde
    inceleyebiliriz.

    Her deneyde:
        - Aynı veri
        - Aynı CV
        - Aynı preprocessing
        - Aynı epoch sayısı
        - Aynı regularization

    Sadece Learning Rate değişir.
    """

    st.subheader(
        "Learning Rate Performans Analizi"
    )
    st.markdown('**Learning Rate:** Her optimizasyon adımının büyüklüğüdür. Çok küçük hız öğrenmeyi yavaşlatabilir, çok büyük hız minimumu aşabilir. Bu bölümde LR=0.01 ifadesi öğrenme hızıdır; Baseline LR ifadesindeki LR ise Logistic Regression anlamındadır.')


    st.info(
        "Bu deney Hafta 09'daki Fare tahmininden "
        "farklı olarak Survived sınıflandırma "
        "başarısını ölçer."
    )

    rates = st.multiselect(
        "Learning Rate Değerleri",
        [
            0.0001,
            0.001,
            0.01,
            0.05,
            0.1
        ],
        default=[
            0.0001,
            0.001,
            0.01,
            0.1
        ]
    )

    epochs = st.slider(
        "Epoch Sayısı",
        100,
        2000,
        1000,
        step=100
    )
    st.markdown('**Epoch:** Eğitim verisinin tamamının bir kez işlenmesidir. 1000 epoch, her fold eğitim verisinin 1000 kez işlenmesi demektir. Daha çok epoch her zaman daha iyi sonuç vermez.')


    if not rates:

        st.warning("Learning Rate seç.")
        return

    if not st.button(
        "Learning Rate Deneylerini Başlat"
    ):
        return

    X, y = get_training_data(df)

    results = []
    fold_results = []

    for lr in rates:

        model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=0.0001,
            learning_rate="constant",
            eta0=lr,
            max_iter=epochs,
            tol=None,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        pipeline = create_pipeline(
            model=model,
            use_scaling=True,
            use_log=False,
            use_features=False
        )

        summary, folds = evaluate_pipeline(
            pipeline,
            X,
            y,
            f"LR={lr}"
        )

        summary["learning_rate"] = lr
        summary["epochs"] = epochs

        results.append(summary)
        fold_results.append(folds)

    display_results(
        results,
        fold_results,
        "learning_rate_experiments",
        baseline_name="LR=0.01"
    )


# =====================================================
# 11. REGULARIZATION DENEYLERİ
# =====================================================

def render_regularization_experiments(df):
    """
    NEDEN REGULARIZATION?

    Model katsayılarını kontrol ederek
    Overfitting riskini azaltmayı amaçlıyoruz.

    L1:
        Bazı katsayıları sıfırlayabilir.

    L2:
        Katsayıları küçültür.

    C:
        Regularization gücünün tersidir.

    L1 ve L2'yi aynı solver ile karşılaştırmak
    için liblinear kullanıyoruz.
    """

    st.subheader("L1 ve L2 Regularization")
    st.table(pd.DataFrame({"C": [0.01, 0.1, 1, 10, 100], "1/C (göreli güç)": [100, 10, 1, 0.1, 0.01], "Yorum": ["Çok güçlü", "Güçlü", "Varsayılan", "Zayıf", "Çok zayıf"]}))
    st.caption("C=1 varsayılan değerdir, en iyi değer olmak zorunda değildir. 1/C ters güç ilişkisini gösterir; kayıp fonksiyonunun tam ölçeklendirmesi solver uygulamasına bağlıdır.")
    st.markdown('**Neden?** Eğitim verisini ezberleme riskini azaltmak için Logistic Regression katsayılarını cezalandırıyoruz. L1 mutlak katsayıları cezalandırır ve bazılarını sıfırlayabilir; L2 katsayıların karelerini cezalandırır ve genellikle küçültür. C öğrenme hızı değildir. C küçüldükçe ceza güçlenir; çok güçlü ceza underfitting oluşturabilir. C büyüdükçe ceza zayıflar; overfitting riski artabilir.')


    c_values = st.multiselect(
        "C Değerleri",
        [0.01, 0.1, 1.0, 10.0, 100.0],
        default=[0.01, 0.1, 1.0, 10.0]
    )
    st.markdown('**Deney planı:** Seçilen her C için L1 ve L2 ayrı ayrı 5-fold CV ile eğitilir. Varsayılan dört C ile 40 fit, beş C ile 50 fit yapılır. Referans L2 C=1.0 (seçilmişse). En yüksek doğrulama f1_mean tercih edilir; küçük farklar kesin üstünlük değildir. LR için uygun L1/L2 ve C kombinasyonu doğrulama sonuçlarıyla araştırılır; Random Forest bu C parametresini kullanmaz.')


    if not c_values:

        st.warning("En az bir C değeri seç.")
        return

    if not st.button(
        "Regularization Deneylerini Başlat"
    ):
        return

    X, y = get_training_data(df)

    results = []
    fold_results = []

    for penalty in ["l1", "l2"]:

        for c in c_values:

            model = LogisticRegression(
                penalty=penalty,
                C=c,
                solver="liblinear",
                max_iter=5000,
                random_state=RANDOM_STATE
            )

            pipeline = create_pipeline(
                model=model,
                use_scaling=True
            )

            name = f"{penalty.upper()} C={c}"

            summary, folds = evaluate_pipeline(
                pipeline,
                X,
                y,
                name
            )

            summary["penalty"] = penalty
            summary["C"] = c

            results.append(summary)
            fold_results.append(folds)

    display_results(
        results,
        fold_results,
        "regularization_experiments",
        baseline_name="L2 C=1.0"
    )


# =====================================================
# 12. HYPERPARAMETER OPTIMIZATION
# =====================================================

def get_parameter_grid(model_name):
    """
    Her algoritmanın kendi hiperparametreleri
    bulunmaktadır.

    Arama uzayları eğitim süresini gereksiz
    artırmamak için sınırlı tutulmuştur.
    """

    grids = {
        "Logistic Regression": {
            "model__C": [
                0.01, 0.1, 1, 10, 100
            ]
        },

        "KNN": {
            "model__n_neighbors": [
                3, 5, 7, 9, 11
            ],
            "model__weights": [
                "uniform", "distance"
            ]
        },

        "Decision Tree": {
            "model__max_depth": [
                3, 5, 8, None
            ],
            "model__min_samples_leaf": [
                2, 5, 10
            ]
        },

        "Random Forest": {
            "model__n_estimators": [
                100, 200
            ],
            "model__max_depth": [
                4, 6, 10, None
            ],
            "model__min_samples_leaf": [
                2, 5
            ]
        },

        "SVM": {
            "model__C": [
                0.1, 1, 10
            ],
            "model__gamma": [
                "scale", 0.01, 0.1
            ]
        },

        "SGDClassifier": {
            "model__eta0": [
                0.001, 0.01, 0.1
            ],
            "model__alpha": [
                0.0001, 0.001
            ]
        }
    }

    return grids[model_name]


def render_hyperparameter_search(df):

    st.subheader("GridSearchCV")
    st.markdown('**Hiperparametre neden seçilir?** Modelin öğrenme biçimini ve karmaşıklığını ayarlayarak görülmemiş veride daha iyi genelleme hedeflenir. Weight ve Bias eğitimde öğrenilen parametrelerdir; C, ağaç derinliği ve komşu sayısı eğitim öncesi belirlenen hiperparametrelerdir. GridSearchCV tanımlanan kombinasyonları 5-fold CV ile karşılaştırır ve en yüksek ortalama F1 değerini seçer.')

    st.caption('Aday hiperparametreleri CV ile karşılaştırır; bağımsız test kullanılmaz.')

    st.info(
        "En iyi hiperparametre F1 Score "
        "üzerinden seçilir. Bağımsız Test "
        "kümesi kullanılmaz."
    )

    models = create_models()

    model_name = st.selectbox(
        "Optimize Edilecek Model",
        [
            name for name in models
            if name != "DummyClassifier"
        ]
    )

    param_grid = get_parameter_grid(
        model_name
    )

    st.write(
        "Denenecek Hiperparametreler:",
        param_grid
    )

    if not st.button("GridSearch Başlat"):
        return

    X, y = get_training_data(df)

    config = models[model_name]

    pipeline = create_pipeline(
        model=config["model"],
        use_scaling=config["scaling"]
    )

    # Optimizasyon öncesi referans performansı.

    baseline, baseline_folds = (
        evaluate_pipeline(
            pipeline,
            X,
            y,
            "Before Optimization"
        )
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=SCORING,
        refit="f1",
        cv=create_cv(),
        n_jobs=-1,
        return_train_score=True,
        error_score="raise"
    )

    with st.spinner(
        "Hiperparametreler deneniyor..."
    ):

        search.fit(X, y)

    st.write(
        "En İyi Parametreler:",
        search.best_params_
    )

    optimized, optimized_folds = (
        evaluate_pipeline(
            search.best_estimator_,
            X,
            y,
            "After Optimization"
        )
    )

    delta = (
        optimized["f1_mean"]
        - baseline["f1_mean"]
    ) * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Önceki CV F1",
        f"{baseline['f1_mean']:.4f}"
    )

    c2.metric(
        "Optimize CV F1",
        f"{optimized['f1_mean']:.4f}"
    )

    c3.metric(
        "F1 Değişimi",
        f"{delta:+.2f} yüzde puan"
    )

    st.warning(
        "Bu iyileşme aynı CV bölmeleri üzerinde "
        "seçilmiş hiperparametrelerin sonucudur. "
        "Bağımsız test iyileşmesi olarak yorumlanamaz."
    )

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
    )

    display_results(
        [baseline, optimized],
        [baseline_folds, optimized_folds],
        f"optimization_{safe_name}",
        baseline_name="Before Optimization"
    )

    search_results = pd.DataFrame(
        search.cv_results_
    )

    columns = [
        "params",
        "mean_test_accuracy",
        "mean_test_f1",
        "std_test_f1",
        "mean_test_roc_auc",
        "rank_test_f1"
    ]

    search_results = (
        search_results[columns]
        .sort_values("rank_test_f1")
    )

    st.subheader(
        "Tüm Hiperparametre Sonuçları"
    )
    st.markdown('**Tablo:** params = denenen ayarlar; mean_test_accuracy, mean_test_f1 ve mean_test_roc_auc = doğrulama fold ortalamaları; std_test_f1 = fold değişkenliği; rank_test_f1 = F1 sırası (1 en iyi). Buradaki test sözcüğü CV doğrulama bölümüdür, ayrılmış bağımsız test değildir.')


    st.dataframe(
        search_results,
        use_container_width=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    search_results.to_csv(
        OUTPUT_DIR
        / f"gridsearch_{safe_name}.csv",
        index=False
    )


# =====================================================
# 13. KAYDEDİLMİŞ AKADEMİK DENEYLER
# =====================================================

def render_saved_experiments():

    st.subheader(
        "Hafta 10 — Kaydedilen Ders Deneyleri"
    )

    st.info(
        "Bu bölüm Hafta 13'te hazırlanacak "
        "performans katkı analizinin veri kaynağıdır."
    )

    files = sorted(
        OUTPUT_DIR.glob("*_summary.csv")
    )

    if not files:

        st.warning(
            "Henüz kaydedilmiş deney bulunmuyor. "
            "Önce ilgili deneyleri çalıştır."
        )

        return

    selected_file = st.selectbox(
        "Deney Dosyası",
        files,
        format_func=lambda path: path.name
    )

    results = pd.read_csv(
        selected_file
    )
    render_metric_guide()

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        results.set_index("Experiment")[
            [
                "accuracy_mean",
                "f1_mean",
                "roc_auc_mean"
            ]
        ]
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"Kayıtlı deneylerin CV ortalamaları gösterilir. F1 bakımından en yüksek kayıt: {results.loc[results['f1_mean'].idxmax(), 'Experiment']}. Farklı deney koşulları varsa doğrudan nedensel karşılaştırma yapmayın; bunlar nihai test skorları değildir.")

    if "f1_delta_pp" in results:

        st.subheader(
            "Model Başarısına Katkı"
        )

        st.bar_chart(
            results.set_index(
                "Experiment"
            )["f1_delta_pp"]
        )
        st.markdown("**Grafik nasıl yorumlanır?**")
        st.info("Çubuklar her deneyin kendi referansına göre F1 değişimini yüzde puan olarak gösterir. Pozitif değer katkı, negatif değer kayıp; farklı referanslar aynı başlangıç anlamına gelmez.")

    st.download_button(
        "Rapor Verisini İndir",
        data=results.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=selected_file.name,
        mime="text/csv"
    )


# =====================================================
# 14. HAFTA ÖZETİ
# =====================================================

def render_summary():

    st.subheader(
        "Hafta 10 — Neyi Neden Kullandık?"
    )

    summary = [
        (
            "DummyClassifier",
            "Temel başarı referansı"
        ),
        (
            "Logistic Regression",
            "Yorumlanabilir sınıflandırma"
        ),
        (
            "Sigmoid",
            "Olasılık tahmini"
        ),
        (
            "Binary Cross Entropy",
            "Sınıflandırma kaybı"
        ),
        (
            "KNN",
            "Benzer yolcular üzerinden tahmin"
        ),
        (
            "Decision Tree",
            "Karar kuralları öğrenmek"
        ),
        (
            "Random Forest",
            "Ağaç topluluğuyla genelleme"
        ),
        (
            "SVM",
            "Alternatif karar sınırı"
        ),
        (
            "SGDClassifier",
            "Learning Rate katkı analizi"
        ),
        (
            "L1 / L2",
            "Regularization karşılaştırması"
        ),
        (
            "GridSearchCV",
            "Hiperparametre seçimi"
        ),
        (
            "Stratified K-Fold",
            "Adil model karşılaştırması"
        ),
        (
            "Pipeline",
            "Data Leakage riskini azaltmak"
        ),
        (
            "CSV kayıtları",
            "Akademik rapor hazırlamak"
        )
    ]

    st.dataframe(
        pd.DataFrame(
            summary,
            columns=[
                "Yöntem",
                "Kullanım Nedeni"
            ]
        ),
        hide_index=True,
        use_container_width=True
    )


# =====================================================
# 15. STREAMLIT ANA EKRANI
# =====================================================

def render(df):

    st.title(
        "Hafta 10 — Model Eğitimi"
    )
    st.caption('Ders akışındaki yeri: Bu hafta model eğitimi ve ön karşılaştırma yapılır. Metrikler Hafta 11’de detaylandırılacak.')
    st.markdown('**CV (Cross Validation / Çapraz Doğrulama):** Eğitim kümesi 5 parçaya ayrılır. Her turda 4 parça eğitim, 1 parça doğrulama için kullanılır; her parça bir kez doğrulama olur. Stratified K-Fold, hayatta kalan ve kalmayan yolcu oranlarını yaklaşık korur. Bağımsız test kümesi bu deneylerde kullanılmaz. LR = Logistic Regression, RF = Random Forest; Learning Rate bölümündeki LR ise öğrenme hızıdır.')


    st.markdown('**Amaç:** Hayatta kalma sınıflandırıcılarını eğitmek ve karşılaştırmak.\n\n**Neden gerekli?** Tek bir algoritmanın her veri setinde en iyi olacağı varsayılamaz.\n\n**Titanic uygulaması:** Eğitim kümesinde 5-fold stratified CV ile algoritma, ön işleme ve hiperparametre deneyleri yapılır.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('Bu haftanın ön karşılaştırmalarında F1 kullanılır; metrikler Hafta 11’de ayrıntılı öğrenilecek. Nihai akademik seçim dersler tamamlandıktan sonra yapılacak.')
    st.caption('Bu haftanın ön karşılaştırmalarında F1 kullanılır; metrikler Hafta 11’de ayrıntılı öğrenilecek. Nihai akademik seçim dersler tamamlandıktan sonra yapılacak.')

    with st.expander(
        "Bu haftanın amacı ve yöntem seçimleri"
    ):

        st.markdown(__doc__)

    X, y = get_training_data(df)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Train Yolcu Sayısı",
        len(X)
    )

    c2.metric(
        "CV Fold Sayısı",
        N_SPLITS
    )

    c3.metric(
        "Test Kullanımı",
        "Kapalı"
    )

    selected = st.radio(
        "Ders Bölümü",
        [
            "Algoritma Karşılaştırması",
            "Veri Hazırlama Deneyleri",
            "Learning Rate Deneyleri",
            "Regularization Deneyleri",
            "GridSearchCV",
            "Kaydedilen Ders Deneyleri",
            "Hafta Özeti"
        ],
        horizontal=True
    )

    # Seçili ders için kalıcı öğretim notu (model eğitiminden bağımsız).
    ders_notlari = {'Algoritma Karşılaştırması': ('Sınıflandırıcılar farklı karar kuralları öğrenir; Dummy çoğunluk sınıfı referansıdır.', 'LR, KNN, SVM, Decision Tree ve Random Forest aynı doğrulama bölmelerinde karşılaştırılacak.', 'Aynı CV bölmelerindeki F1, recall ve accuracy değerlerini birlikte oku; küçük fark kesin üstünlük değildir.'), 'Veri Hazırlama Deneyleri': ('Imputation, scaling, log dönüşümü, feature engineering ve sınıf ağırlığı farklı veri sorunlarını hedefler.', 'Median, scaling, log, feature engineering ve class weight etkilerini referans LR ile ölçüyoruz.', 'Her değişikliği referansa göre değerlendir; tek modeldeki kazanımı bütün modellere genelleme.'), 'Learning Rate Deneyleri': ('SGDClassifier öğrenme hızına duyarlıdır; hız optimizasyon adımlarını belirler.', 'Farklı hızları SGDClassifier ile karşılaştırıyoruz; Random Forest için bu hiperparametre yoktur.', 'En yüksek validation F1 ve istikrarlı sonuçları birlikte değerlendir.'), 'Regularization Deneyleri': ('Regularization (düzenlileştirme), aşırı karmaşıklığı cezalandırır. L1 katsayıları sıfırlayabilir, L2 küçültür.', 'L1 ve L2 ile farklı C değerlerini aynı CV bölmelerinde karşılaştırıyoruz; seçim deney sonucuna bağlıdır.', 'C küçüldükçe LR düzenlileştirmesi güçlenir; en iyi değer CV ile seçilir.'), 'GridSearchCV': ('GridSearchCV, tanımlı hiperparametre kombinasyonlarını CV ile dener.', 'Her modelin aday hiperparametreleri denenir; en yüksek doğrulama F1 değeri bu dersin ön seçimini belirler.', 'En iyi validation F1 değerini oku; arama sonucu bağımsız test skoru değildir.'), 'Kaydedilen Ders Deneyleri': ('Kaydedilen deney tabloları yöntemlerin karşılaştırılmasını ve tekrar incelenmesini sağlar.', 'Bu ekran yalnızca Hafta 10 ders deneylerinin kayıtlarını gösterir; akademik deneyler daha sonra yapılacak.', 'Aynı veri bölmesi ve metrikle karşılaştır; eski CSV güncel çalışmayı temsil etmeyebilir.'), 'Hafta Özeti': ('Model eğitimi ve seçim ölçütlerinin özeti.', 'Bu hafta ön karşılaştırma için F1 kullanılır; Hafta 11 metrikleri ayrıntılı açıklar. Nihai seçim akademik deneylere bırakılır.', 'CV ile model seç, bağımsız testi seçimden sonra değerlendir.')}
    tanim, proje, yorum = ders_notlari[selected]
    st.markdown(f"#### { selected } — Neden bu konu var?")
    st.markdown(f"**Nedir ve ne zaman kullanılır?** {tanim}\n\n**Titanic projesinde kullanım ve seçim gerekçesi:** {proje}\n\n**Sonuçtan ne anlamalıyız?** {yorum}")

    st.divider()

    if selected == "Algoritma Karşılaştırması":

        render_model_comparison(df)

    elif selected == "Veri Hazırlama Deneyleri":

        render_preprocessing_experiments(df)

    elif selected == "Learning Rate Deneyleri":

        render_learning_rate_experiments(df)

    elif selected == "Regularization Deneyleri":

        render_regularization_experiments(df)

    elif selected == "GridSearchCV":

        render_hyperparameter_search(df)

    elif selected == "Kaydedilen Ders Deneyleri":

        render_saved_experiments()

    else:

        render_summary()