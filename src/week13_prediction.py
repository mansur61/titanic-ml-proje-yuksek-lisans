
"""
HAFTA 13 — MODEL SEÇİMİ, TAHMİN VE MODEL KAYDETME

AMAÇ:
Önceki haftalarda öğrendiğimiz makine öğrenmesi
yöntemlerini bir araya getirerek kullanılabilir
bir Titanic sınıflandırma modeli oluşturmak.

NEDEN BU YÖNTEMLERİ KULLANIYORUZ?

1. DummyClassifier:
   Model başarısını ölçmek için referans oluşturur.

2. Logistic Regression:
   Yorumlanabilir bir sınıflandırma modelidir.

3. Decision Tree:
   Doğrusal olmayan karar kurallarını öğrenir.

4. Random Forest:
   Birden fazla ağacın tahminini birleştirir.

5. KNN:
   Benzer yolcular üzerinden tahmin yapar.

6. SVM:
   Sınıflar arasında uygun karar sınırını öğrenir.

7. Stratified K-Fold:
   Validation bölümlerinde sınıf oranlarını korur.

8. GridSearchCV:
   Belirlenen bütün parametre kombinasyonlarını dener.

9. RandomizedSearchCV:
   Belirli sayıda parametre kombinasyonunu örnekler.

10. Pipeline:
    Eğitim ve tahmin süreçlerinde aynı veri dönüşümlerinin
    uygulanmasını sağlar. Data Leakage riskini azaltır.

11. Learning Curve:
    Eğitim veri miktarının performansa etkisini gösterir.

12. Validation Curve:
    Hyperparameter değerinin performansa etkisini gösterir.

13. Joblib:
    Eğitilmiş Pipeline nesnesini kaydeder.

14. Metadata:
    Modelin eğitim bilgilerini ve sürümlerini saklar.

15. Inference:
    Eğitilmiş modelle yeni gözlemler için tahmin üretir.

16. Kaggle Submission:
    Etiketsiz Kaggle test verisi için tahmin dosyası üretir.

NEDEN BÜTÜN YÖNTEMLERİ KULLANMIYORUZ?

SMOTE, PCA, RFE, alternatif Imputation ve dönüşüm
yöntemlerinin model başarısına katkısı garanti değildir.

Bu yöntemlerin kontrollü performans deneyleri,
literatür taraması ve akademik raporlaması
dersler tamamlandıktan sonra yapılacaktır.

Bu haftadaki model seçimi eğitim amaçlıdır.
Akademik araştırmanın nihai modeli değildir.

Bağımsız test değerlendirmesi varsayılan olarak
çalıştırılmaz. Akademik deneylerden sonra kullanılmalıdır.
"""

import json
import hashlib
import platform
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.base import clone, BaseEstimator, TransformerMixin

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV,
    learning_curve,
    validation_curve,
    ParameterGrid
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    log_loss,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from src.week04_transformations import split_data
from utils.data_loader import load_data


# =====================================================
# 1. DOSYA YOLLARI VE SABİTLER
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_PATH = MODEL_DIR / "titanic_model.joblib"

METADATA_PATH = MODEL_DIR / "titanic_metadata.json"

SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"

KAGGLE_MODEL_PATH = MODEL_DIR / "titanic_kaggle_model.joblib"

RANDOM_STATE = 42
CV_FOLDS = 5

RAW_FEATURES = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked",
    "Name",
    "Cabin"
]

NUMERICAL_FEATURES = [
    "Age",
    "LogFare",
    "SibSp",
    "Parch",
    "FamilySize",
    "FarePerPerson"
]

CATEGORICAL_FEATURES = [
    "Sex",
    "Embarked",
    "Pclass",
    "Title",
    "Deck",
    "IsAlone",
    "HasCabin"
]

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy"
}


# =====================================================
# 2. FEATURE ENGINEERING
# =====================================================

class TitanicFeatureEngineer(
    BaseEstimator,
    TransformerMixin
):
    """
    Ham yolcu bilgilerinden yeni özellikler üretir.

    Neden özel Transformer yazıyoruz?

    Feature Engineering işlemlerini Pipeline içerisine
    dahil ederek eğitim, test ve inference aşamalarında
    aynı dönüşümlerin uygulanmasını sağlıyoruz.

    Bu sınıf veri setinden istatistik öğrenmez.
    Her yolcunun özelliklerini kendi bilgileriyle üretir.
    """

    def fit(self, X, y=None):

        return self

    def transform(self, X):

        data = X.copy()

        data["FamilySize"] = (
            data["SibSp"]
            + data["Parch"]
            + 1
        )

        data["IsAlone"] = (
            data["FamilySize"] == 1
        ).astype(int)

        data["Title"] = (
            data["Name"]
            .str.extract(
                r",\s*([^.]*)\.",
                expand=False
            )
            .str.strip()
            .fillna("Unknown")
        )

        data["HasCabin"] = (
            data["Cabin"].notna()
        ).astype(int)

        data["Deck"] = (
            data["Cabin"]
            .str[0]
            .fillna("Unknown")
        )

        data["LogFare"] = np.log1p(
            data["Fare"]
        )

        data["FarePerPerson"] = (
            data["Fare"]
            / data["FamilySize"]
        )

        return data


# =====================================================
# 3. VERİ HAZIRLAMA
# =====================================================

def prepare_data(df):
    """
    Önceki haftalardaki aynı Train/Test ayrımını kullanır.

    891 gözlem:
    - 712 Training
    - 179 Holdout Test

    Test verisi model seçiminde kullanılmaz.
    """

    train, test = split_data(df)

    X_train = train[RAW_FEATURES].copy()
    y_train = train["Survived"].astype(int)

    X_test = test[RAW_FEATURES].copy()
    y_test = test["Survived"].astype(int)

    return X_train, X_test, y_train, y_test


def create_cv():

    return StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


# =====================================================
# 4. PREPROCESSOR
# =====================================================

def create_preprocessor(use_scaler=True):
    """
    Sayısal özelliklerde Median Imputation kullanıyoruz.

    Kategorik özelliklerde Mode Imputation ve
    OneHotEncoder kullanıyoruz.

    Pclass sıralı bir değişkendir. Bu uygulamada
    sınıflar arasında eşit sayısal uzaklık varsaymamak
    için OneHotEncoder ile temsil ediyoruz.

    StandardScaler:
    Logistic Regression, KNN ve SVM için kullanılır.

    Decision Tree ve Random Forest için zorunlu değildir.
    """

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]

    if use_scaler:

        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        numerical_steps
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

    return ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            NUMERICAL_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])


# =====================================================
# 5. MODEL TANIMLARI
# =====================================================

def get_models():

    return {
        "DummyClassifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE
        )
    }


def create_model_pipeline(model_name):
    """
    Her model için uygun preprocessing oluşturulur.

    Pipeline sırası:
    Feature Engineering
    -> Imputation
    -> Scaling / Encoding
    -> Model

    CV sırasında bütün öğrenilebilir dönüşümler
    yalnızca ilgili fold'un eğitim kısmında fit edilir.
    """

    models = get_models()

    use_scaler = model_name in [
        "Logistic Regression",
        "KNN",
        "SVM"
    ]

    return Pipeline([
        (
            "features",
            TitanicFeatureEngineer()
        ),
        (
            "preprocessor",
            create_preprocessor(use_scaler)
        ),
        (
            "model",
            models[model_name]
        )
    ])


# =====================================================
# 6. HYPERPARAMETER ALANLARI
# =====================================================

def get_parameter_grid(model_name):

    grids = {

        "Logistic Regression": {
            "model__C": [
                0.01, 0.1, 1, 10, 100
            ],
            "model__class_weight": [
                None, "balanced"
            ]
        },

        "Decision Tree": {
            "model__max_depth": [
                3, 5, 8, None
            ],
            "model__min_samples_split": [
                2, 5, 10
            ],
            "model__min_samples_leaf": [
                1, 3, 5
            ]
        },

        "Random Forest": {
            "model__n_estimators": [
                100, 200
            ],
            "model__max_depth": [
                3, 5, 10, None
            ],
            "model__min_samples_leaf": [
                1, 3, 5
            ]
        },

        "KNN": {
            "model__n_neighbors": [
                3, 5, 7, 11, 15
            ],
            "model__weights": [
                "uniform", "distance"
            ]
        },

        "SVM": {
            "model__C": [
                0.1, 1, 10
            ],
            "model__gamma": [
                "scale", 0.01, 0.1, 1
            ],
            "model__kernel": [
                "rbf"
            ]
        }
    }

    return grids.get(model_name, {})


# =====================================================
# 7. MODEL KARŞILAŞTIRMA
# =====================================================

def compare_models(X_train, y_train):
    """
    Bütün modeller aynı CV bölümlerinde değerlendirilir.

    Buradaki amaç başlangıç modellerini karşılaştırmaktır.

    Hyperparameter optimizasyonu henüz uygulanmaz.
    Holdout test kullanılmaz.
    """

    results = []

    for model_name in get_models():

        pipeline = create_model_pipeline(
            model_name
        )

        scores = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=create_cv(),
            scoring=SCORING,
            return_train_score=True,
            n_jobs=1,
            error_score="raise"
        )

        results.append({
            "Model": model_name,

            "Train F1":
                scores["train_f1"].mean(),

            "Validation Accuracy":
                scores["test_accuracy"].mean(),

            "Validation Precision":
                scores["test_precision"].mean(),

            "Validation Recall":
                scores["test_recall"].mean(),

            "Validation F1":
                scores["test_f1"].mean(),

            "F1 Std":
                scores["test_f1"].std(),

            "ROC-AUC":
                scores["test_roc_auc"].mean(),

            "Balanced Accuracy":
                scores[
                    "test_balanced_accuracy"
                ].mean(),

            "Fit Time":
                scores["fit_time"].mean()
        })

    return pd.DataFrame(results)


# =====================================================
# 8. HYPERPARAMETER TUNING
# =====================================================

def optimize_model(
    model_name,
    X_train,
    y_train,
    search_method="GridSearchCV",
    scoring="f1",
    n_iter=10
):
    """
    Modelin uygun hyperparameter değerlerini arar.

    refit=scoring:
    En iyi parametreleri seçtikten sonra modeli
    bütün eğitim verisiyle yeniden eğitir.

    n_jobs=1:
    Yerel bilgisayarda işlemci ve bellek kullanımını
    daha kontrollü tutmak için seçilmiştir.
    """

    pipeline = create_model_pipeline(
        model_name
    )

    param_grid = get_parameter_grid(
        model_name
    )

    common_params = {
        "estimator": pipeline,
        "cv": create_cv(),
        "scoring": SCORING,
        "refit": scoring,
        "n_jobs": 1,
        "return_train_score": True,
        "error_score": "raise"
    }

    if search_method == "GridSearchCV":

        search = GridSearchCV(
            param_grid=param_grid,
            **common_params
        )

    else:

        total = len(
            ParameterGrid(param_grid)
        )

        search = RandomizedSearchCV(
            param_distributions=param_grid,
            n_iter=min(n_iter, total),
            random_state=RANDOM_STATE,
            **common_params
        )

    search.fit(X_train, y_train)

    return search


# =====================================================
# 9. MODEL DEĞERLENDİRME
# =====================================================

def get_positive_probability(model, X):

    classes = list(model.classes_)

    positive_index = classes.index(1)

    return model.predict_proba(X)[
        :, positive_index
    ]


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    probabilities = get_positive_probability(
        model,
        X
    )

    return {
        "Accuracy": accuracy_score(
            y, predictions
        ),

        "Precision": precision_score(
            y,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y,
            predictions,
            zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y, probabilities
        ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y, predictions
            ),

        "Log Loss": log_loss(
            y,
            probabilities,
            labels=[0, 1]
        )
    }


def show_figure(fig):

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


def show_evaluation(model, X, y):

    metrics = evaluate_model(
        model, X, y
    )

    st.dataframe(
        pd.DataFrame(
            metrics.items(),
            columns=["Metric", "Value"]
        ).round(4),
        hide_index=True
    )

    predictions = model.predict(X)

    probabilities = get_positive_probability(
        model, X
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(6, 4)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Not Survived",
            "Survived"
        ],
        yticklabels=[
            "Not Survived",
            "Survived"
        ],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"Satırlar gerçek, sütunlar tahmin. TN={matrix[0,0]}, FP={matrix[0,1]}, FN={matrix[1,0]}, TP={matrix[1,1]}. Köşegen doğru tahminlerdir; FP yanlış yaşadı, FN yanlış öldü tahminidir. Bu grafik verilen değerlendirme kümesine aittir.")

    report = classification_report(
        y,
        predictions,
        output_dict=True,
        zero_division=0
    )

    st.subheader("Classification Report")

    st.dataframe(
        pd.DataFrame(report).T.round(4)
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4)
    )

    RocCurveDisplay.from_predictions(
        y,
        probabilities,
        ax=axes[0]
    )

    axes[0].plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    PrecisionRecallDisplay.from_predictions(
        y,
        probabilities,
        ax=axes[1]
    )

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"Sol ROC: X yanlış pozitif oranı, Y recall; sol üst ideal, köşegen rastgele referans. AUC={roc_auc_score(y, probabilities):.4f}. Sağ PR: X recall, Y precision; sağ üst tercih edilir. İkisi farklı eşiklerdeki performansı gösterir, tek bir accuracy değeri değildir.")

    return metrics


# =====================================================
# 10. MODEL KAYDETME VE YÜKLEME
# =====================================================

def save_model(model, metadata):
    """
    Yalnızca sınıflandırıcıyı değil, bütün eğitilmiş
    Pipeline nesnesini kaydediyoruz.

    Böylece Imputer, Scaler, Encoder ve Feature
    Engineering adımları da saklanır.
    """

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4,
            default=str
        )


def load_saved_model():
    """
    Joblib dosyaları güvenilmeyen kaynaklardan
    yüklenmemelidir.

    Yalnızca kendi oluşturduğumuz yerel modeli
    yüklüyoruz.
    """

    if not MODEL_PATH.exists():

        return None, None

    model = joblib.load(
        MODEL_PATH
    )

    metadata = {}

    if METADATA_PATH.exists():

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

    return model, metadata


def create_metadata(
    model_name,
    search,
    X_train,
    y_train,
    scoring,
    search_method
):

    train_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            X_train.assign(
                Survived=y_train
            ),
            index=True
        ).values.tobytes()
    ).hexdigest()

    return {
        "model_name": model_name,

        "created_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "purpose":
            "Week 13 educational model",

        "training_size": len(X_train),

        "training_data_hash": train_hash,

        "random_state": RANDOM_STATE,

        "cv_folds": CV_FOLDS,

        "selection_metric": scoring,

        "search_method": search_method,

        "best_params": search.best_params_,

        "cv_score": float(
            search.best_score_
        ),

        "raw_features": RAW_FEATURES,

        "python_version":
            platform.python_version(),

        "sklearn_version":
            sklearn.__version__,

        "numpy_version":
            np.__version__,

        "pandas_version":
            pd.__version__,

        "joblib_version":
            joblib.__version__,

        "test_score": None
    }


# =====================================================
# 11. MODEL KARŞILAŞTIRMA EKRANI
# =====================================================

def render_model_comparison(
    X_train,
    y_train
):

    st.subheader(
        "Baseline ve Model Karşılaştırması"
    )

    st.info(
        "Bütün modeller aynı Stratified 5-Fold "
        "Cross Validation bölümlerinde karşılaştırılır. "
        "Bağımsız test verisi kullanılmaz."
    )

    metric = st.selectbox(
        "Sıralama Metriği",
        [
            "Validation F1",
            "Validation Accuracy",
            "Validation Recall",
            "ROC-AUC",
            "Balanced Accuracy"
        ]
    )

    if st.button(
        "Bütün Modelleri Karşılaştır"
    ):

        with st.spinner(
            "Modeller eğitiliyor..."
        ):

            results = compare_models(
                X_train,
                y_train
            )

        st.session_state[
            "week13_comparison"
        ] = results

    results = st.session_state.get(
        "week13_comparison"
    )

    if results is None:

        return

    results = results.sort_values(
        metric,
        ascending=False
    )

    st.dataframe(
        results.round(4),
        hide_index=True
    )

    best = results.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "En Yüksek Skorlu Model",
        best["Model"]
    )

    c2.metric(
        metric,
        f"{best[metric]:.4f}"
    )

    c3.metric(
        "F1 Std",
        f"{best['F1 Std']:.4f}"
    )

    plot_data = results.set_index("Model")[
        [
            "Validation Accuracy",
            "Validation F1",
            "ROC-AUC"
        ]
    ]

    st.bar_chart(plot_data)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X model, Y ortalama CV skoru. Seçili {metric} ölçütünde {best['Model']} önde ({best[metric]:.4f}). F1 pozitif sınıf dengesini, accuracy genel doğruluğu, AUC sıralamayı ölçer. Nihai test sonucu değildir.")

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        results["Model"],
        results["Validation F1"],
        yerr=results["F1 Std"],
        capsize=5
    )

    ax.set_ylabel("Validation F1")
    ax.set_ylim(0, 1.05)

    ax.tick_params(
        axis="x",
        rotation=25
    )

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info("Çubuk yüksekliği ortalama validation F1, hata çizgileri fold standart sapmasıdır (güven aralığı değil). Yüksek ortalama ve düşük değişkenlik tercih edilebilir; küçük farklar kesin üstünlük kanıtı değildir.")

    st.caption(
        "Hata çubukları fold standart sapmasını "
        "gösterir; güven aralığı değildir."
    )

    baseline = results.loc[
        results["Model"] == "DummyClassifier",
        "Validation F1"
    ].iloc[0]

    results["F1 Gain vs Dummy (pp)"] = (
        results["Validation F1"] - baseline
    ) * 100

    st.subheader(
        "Baseline'a Göre Performans Farkı"
    )

    st.dataframe(
        results[
            [
                "Model",
                "Validation F1",
                "F1 Gain vs Dummy (pp)"
            ]
        ].round(4),
        hide_index=True
    )

    st.download_button(
        "Model Karşılaştırma CSV",
        results.to_csv(index=False),
        file_name="week13_model_comparison.csv",
        mime="text/csv"
    )

    st.caption(
        "Bunlar eğitim amaçlı başlangıç sonuçlarıdır. "
        "Akademik kontrollü deneyler henüz yapılmamıştır."
    )


# =====================================================
# 12. TUNING EKRANI
# =====================================================

def render_tuning(X_train, y_train):

    st.subheader(
        "Hyperparameter Optimization"
    )

    model_name = st.selectbox(
        "Model",
        [
            name for name in get_models()
            if name != "DummyClassifier"
        ]
    )

    search_method = st.radio(
        "Arama Yöntemi",
        [
            "GridSearchCV",
            "RandomizedSearchCV"
        ],
        horizontal=True
    )

    scoring = st.selectbox(
        "Model Seçim Metriği",
        [
            "f1",
            "accuracy",
            "recall",
            "precision",
            "roc_auc",
            "balanced_accuracy"
        ]
    )

    grid = get_parameter_grid(
        model_name
    )

    st.write("Parametre Alanı")

    st.json(grid)

    total = len(
        ParameterGrid(grid)
    )

    n_iter = total

    if search_method == "RandomizedSearchCV":

        n_iter = st.number_input(
            "Denenecek Kombinasyon Sayısı",
            min_value=1,
            max_value=total,
            value=min(10, total)
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Toplam Kombinasyon",
        total
    )

    c2.metric(
        "Denenen Kombinasyon",
        n_iter
    )

    c3.metric(
        "CV Model Eğitimi",
        n_iter * CV_FOLDS
    )

    st.caption(
        "Son refit ve SVM'in olasılık tahmini için "
        "yaptığı dahili işlemler hariçtir."
    )

    if st.button(
        "Hyperparameter Aramasını Başlat"
    ):

        with st.spinner(
            "Parametreler araştırılıyor..."
        ):

            # Tuning öncesi aynı modelin başarısı

            initial_scores = cross_validate(
                create_model_pipeline(
                    model_name
                ),
                X_train,
                y_train,
                cv=create_cv(),
                scoring=SCORING,
                n_jobs=1,
                error_score="raise"
            )

            search = optimize_model(
                model_name,
                X_train,
                y_train,
                search_method,
                scoring,
                int(n_iter)
            )

        metadata = create_metadata(
            model_name,
            search,
            X_train,
            y_train,
            scoring,
            search_method
        )

        initial_score = float(
            initial_scores[
                f"test_{scoring}"
            ].mean()
        )

        metadata["initial_cv_score"] = (
            initial_score
        )

        metadata["cv_gain_percentage_points"] = (
            search.best_score_ - initial_score
        ) * 100

        st.session_state[
            "week13_search"
        ] = search

        st.session_state[
            "week13_metadata"
        ] = metadata

    search = st.session_state.get(
        "week13_search"
    )

    metadata = st.session_state.get(
        "week13_metadata"
    )

    if search is None:

        return

    st.subheader(
        f"Son Tamamlanan Arama: "
        f"{metadata['model_name']}"
    )

    st.write(
        "Kullanılan metrik:",
        metadata["selection_metric"]
    )

    st.json(
        search.best_params_
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Tuning Öncesi CV",
        f"{metadata['initial_cv_score']:.4f}"
    )

    c2.metric(
        "Tuning Sonrası CV",
        f"{metadata['cv_score']:.4f}"
    )

    c3.metric(
        "Performans Farkı",
        f"{metadata['cv_gain_percentage_points']:+.2f} yp"
    )

    results = pd.DataFrame(
        search.cv_results_
    )

    selected_metric = metadata[
        "selection_metric"
    ]

    rank_column = (
        f"rank_test_{selected_metric}"
    )

    results = results.sort_values(
        rank_column
    )

    columns = [
        "params",
        f"mean_train_{selected_metric}",
        f"mean_test_{selected_metric}",
        f"std_test_{selected_metric}",
        rank_column,
        "mean_fit_time"
    ]

    st.dataframe(
        results[columns],
        hide_index=True
    )

    st.download_button(
        "Tuning Sonuçlarını İndir",
        results.to_csv(index=False),
        file_name="week13_tuning_results.csv",
        mime="text/csv"
    )

    st.warning(
        "Tuning sonrası en iyi CV skoru, aynı "
        "validation bölümlerinde seçildiği için "
        "iyimser olabilir. Bağımsız test başarısı "
        "olarak yorumlanmamalıdır."
    )

    if st.button(
        "Eğitilmiş Pipeline'ı Kaydet"
    ):

        save_model(
            search.best_estimator_,
            metadata
        )

        st.success(
            f"Model kaydedildi: {MODEL_PATH}"
        )


# =====================================================
# 13. LEARNING CURVE
# =====================================================

def render_learning_curve(
    X_train,
    y_train
):
    """
    Eğitim veri miktarı arttığında Training ve
    Validation başarısının nasıl değiştiğini inceler.

    Bağımsız test verisi kullanılmaz.
    """

    st.subheader("Learning Curve")

    model_name = st.selectbox(
        "Model",
        [
            name for name in get_models()
            if name != "DummyClassifier"
        ],
        key="learning_model"
    )

    scoring = st.selectbox(
        "Metrik",
        ["f1", "accuracy", "roc_auc"],
        key="learning_metric"
    )

    if st.button(
        "Learning Curve Oluştur"
    ):

        with st.spinner(
            "Farklı veri miktarları deneniyor..."
        ):

            sizes, train_scores, val_scores = (
                learning_curve(
                    estimator=create_model_pipeline(
                        model_name
                    ),
                    X=X_train,
                    y=y_train,
                    cv=create_cv(),
                    train_sizes=np.linspace(
                        0.2, 1.0, 5
                    ),
                    scoring=scoring,
                    shuffle=True,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    error_score="raise"
                )
            )

        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)

        val_mean = val_scores.mean(axis=1)
        val_std = val_scores.std(axis=1)

        result = pd.DataFrame({
            "Training Size": sizes,
            "Train Score": train_mean,
            "Train Std": train_std,
            "Validation Score": val_mean,
            "Validation Std": val_std
        })

        st.dataframe(
            result.round(4),
            hide_index=True
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        ax.plot(
            sizes,
            train_mean,
            marker="o",
            label="Training"
        )

        ax.plot(
            sizes,
            val_mean,
            marker="o",
            label="Validation"
        )

        ax.fill_between(
            sizes,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.15
        )

        ax.fill_between(
            sizes,
            val_mean - val_std,
            val_mean + val_std,
            alpha=0.15
        )

        ax.set_xlabel(
            "Training Sample Size"
        )

        ax.set_ylabel(scoring)

        ax.legend()
        ax.grid(alpha=0.2)

        show_figure(fig)
        st.markdown("**Grafik nasıl yorumlanır?**")
        st.info(f"X eğitim örneği sayısı, Y {scoring} skoru. Son noktada train={train_mean[-1]:.3f}, validation={val_mean[-1]:.3f}. Gölgeler fold standart sapmasıdır. Validation artıyorsa daha fazla veri faydalı olabilir; büyük train-validation farkı aşırı öğrenme belirtisidir.")

        st.caption(
            "Gölgeli alanlar fold standart sapmasını "
            "gösterir. Güven aralığı değildir."
        )

    st.markdown("""
    ### Grafik nasıl yorumlanır?

    - Train yüksek, Validation düşük:
      Overfitting ihtimali.

    - Train ve Validation düşük:
      Underfitting ihtimali.

    - Validation veri arttıkça yükseliyor:
      Daha fazla veri faydalı olabilir.

    - İki eğri yüksek değerlerde yakınlaşıyor:
      Modelin genelleme performansı olumlu olabilir.
    """)


# =====================================================
# 14. VALIDATION CURVE
# =====================================================

def render_validation_curve(
    X_train,
    y_train
):
    """
    Bir hyperparameter değiştirilirken diğer model
    ayarları sabit tutulur.

    Amaç parametrenin Training ve Validation
    performansına etkisini incelemektir.
    """

    st.subheader("Validation Curve")

    configurations = {
        "Logistic Regression": (
            "model__C",
            [0.01, 0.1, 1, 10, 100]
        ),

        "Decision Tree": (
            "model__max_depth",
            [1, 2, 3, 5, 8, 12]
        ),

        "Random Forest": (
            "model__n_estimators",
            [10, 50, 100, 200, 300]
        ),

        "KNN": (
            "model__n_neighbors",
            [1, 3, 5, 7, 11, 15]
        ),

        "SVM": (
            "model__gamma",
            [0.001, 0.01, 0.1, 1, 10]
        )
    }

    model_name = st.selectbox(
        "Model",
        list(configurations.keys()),
        key="validation_model"
    )

    scoring = st.selectbox(
        "Metrik",
        ["f1", "accuracy", "roc_auc"],
        key="validation_metric"
    )

    parameter, values = configurations[
        model_name
    ]

    st.write(
        "Değiştirilen Parametre:",
        parameter
    )

    st.write("Değerler:", values)

    if st.button(
        "Validation Curve Oluştur"
    ):

        with st.spinner(
            "Parametre değerleri deneniyor..."
        ):

            train_scores, val_scores = (
                validation_curve(
                    estimator=create_model_pipeline(
                        model_name
                    ),
                    X=X_train,
                    y=y_train,
                    param_name=parameter,
                    param_range=values,
                    cv=create_cv(),
                    scoring=scoring,
                    n_jobs=1,
                    error_score="raise"
                )
            )

        result = pd.DataFrame({
            "Parameter": values,

            "Train Score":
                train_scores.mean(axis=1),

            "Validation Score":
                val_scores.mean(axis=1),

            "Validation Std":
                val_scores.std(axis=1)
        })

        st.dataframe(
            result.round(4),
            hide_index=True
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        ax.plot(
            values,
            result["Train Score"],
            marker="o",
            label="Training"
        )

        ax.plot(
            values,
            result["Validation Score"],
            marker="o",
            label="Validation"
        )

        if parameter in [
            "model__C",
            "model__gamma"
        ]:

            ax.set_xscale("log")

        ax.set_xlabel(parameter)
        ax.set_ylabel(scoring)

        ax.legend()
        ax.grid(alpha=0.2)

        show_figure(fig)
        st.markdown("**Grafik nasıl yorumlanır?**")
        st.info(f"X hiperparametre ({parameter}), Y {scoring}. En yüksek validation skoru {result['Validation Score'].max():.4f}, parametre {values[int(np.argmax(result['Validation Score'].to_numpy()))]}. Train yüksekken validation düşüyorsa aşırı öğrenme belirtisi olabilir. C/gamma ekseni logaritmiktir; seçim validation üzerinden yapılır.")

        best = result.loc[
            result["Validation Score"].idxmax()
        ]

        st.metric(
            "En İyi Parametre",
            str(best["Parameter"])
        )

        st.metric(
            "Validation Score",
            f"{best['Validation Score']:.4f}"
        )

        st.download_button(
            "Validation Curve CSV",
            result.to_csv(index=False),
            file_name="validation_curve.csv",
            mime="text/csv"
        )


# =====================================================
# 15. BAĞIMSIZ TEST DEĞERLENDİRMESİ
# =====================================================

def render_holdout_test(
    X_test,
    y_test
):
    """
    Bu bölüm akademik deneyler tamamlandıktan
    sonra kullanılmalıdır.

    Model seçiminde test sonuçları kullanılmaz.
    """

    st.subheader(
        "Holdout Test Evaluation"
    )

    st.warning(
        "Akademik performans deneyleri henüz "
        "tamamlanmadıysa bu bölümü çalıştırmayın. "
        "Model ve hyperparameter seçimleri "
        "kesinleştikten sonra test değerlendirilmelidir."
    )

    model, metadata = load_saved_model()

    if model is None:

        st.info(
            "Önce Tuning bölümünden model eğitip "
            "kaydetmelisiniz."
        )

        return

    st.json(metadata)

    confirmed = st.checkbox(
        "Model seçimi tamamlandı. "
        "Bağımsız test sonucunu görmek istiyorum."
    )

    if st.button(
        "Nihai Test Değerlendirmesi",
        disabled=not confirmed
    ):

        metrics = show_evaluation(
            model,
            X_test,
            y_test
        )

        metadata["test_score"] = metrics

        with open(
            METADATA_PATH,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        pd.DataFrame(
            metrics.items(),
            columns=["Metric", "Value"]
        ).to_csv(
            OUTPUT_DIR / "holdout_metrics.csv",
            index=False
        )

        st.success(
            "Test sonuçları kaydedildi."
        )


# =====================================================
# 16. TEK YOLCU TAHMİNİ
# =====================================================

def render_single_prediction():
    """
    Inference sırasında fit çağrılmaz.

    Kaydedilmiş model yüklenir ve predict /
    predict_proba fonksiyonları kullanılır.
    """

    st.subheader(
        "Yeni Yolcu Tahmini"
    )

    model, metadata = load_saved_model()

    if model is None:

        st.info(
            "Önce model eğitip kaydedin."
        )

        return

    st.write(
        "Aktif Model:",
        metadata.get(
            "model_name",
            "Saved Model"
        )
    )

    with st.form(
        "passenger_prediction_form"
    ):

        c1, c2 = st.columns(2)

        with c1:

            sex = st.selectbox(
                "Cinsiyet",
                ["female", "male"]
            )

            age = st.number_input(
                "Yaş",
                min_value=0.0,
                max_value=100.0,
                value=28.0
            )

            age_missing = st.checkbox(
                "Yaş bilgisi bilinmiyor"
            )

            pclass = st.selectbox(
                "Yolcu Sınıfı",
                [1, 2, 3]
            )

            fare = st.number_input(
                "Bilet Ücreti",
                min_value=0.0,
                value=75.0
            )

            title = st.selectbox(
                "Unvan",
                [
                    "Mr",
                    "Mrs",
                    "Miss",
                    "Master",
                    "Dr",
                    "Rev"
                ]
            )

        with c2:

            sibsp = st.number_input(
                "Kardeş / Eş Sayısı",
                min_value=0,
                max_value=15,
                value=0
            )

            parch = st.number_input(
                "Ebeveyn / Çocuk Sayısı",
                min_value=0,
                max_value=15,
                value=0
            )

            embarked = st.selectbox(
                "Biniş Limanı",
                ["S", "C", "Q"]
            )

            cabin = st.text_input(
                "Kabin Numarası",
                value="C85"
            )

        submitted = st.form_submit_button(
            "Hayatta Kalma Tahmini Yap"
        )

    if submitted:

        passenger = pd.DataFrame([{
            "Pclass": pclass,

            "Sex": sex,

            "Age":
                np.nan if age_missing else age,

            "SibSp": sibsp,

            "Parch": parch,

            "Fare": fare,

            "Embarked": embarked,

            "Name":
                f"Example, {title}. Passenger",

            "Cabin":
                cabin.strip()
                if cabin.strip()
                else np.nan
        }])

        prediction = int(
            model.predict(passenger)[0]
        )

        probability = float(
            get_positive_probability(
                model,
                passenger
            )[0]
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Hayatta Kalma Olasılığı",
            f"{probability:.2%}"
        )

        c2.metric(
            "Hayatta Kalamama Olasılığı",
            f"{1-probability:.2%}"
        )

        st.progress(probability)

        if prediction == 1:

            st.success(
                "Model Tahmini: Survived = 1"
            )

        else:

            st.info(
                "Model Tahmini: Survived = 0"
            )

        st.caption(
            "Bunlar modelin tahmin ettiği olasılıklardır. "
            "Olasılık kalibrasyonu ayrıca doğrulanmamıştır."
        )

        st.write("Ham Yolcu Bilgileri")

        st.dataframe(
            passenger,
            hide_index=True
        )

        engineered = model.named_steps[
            "features"
        ].transform(passenger)

        st.write(
            "Otomatik Üretilen Özellikler"
        )

        st.dataframe(
            engineered[
                [
                    "FamilySize",
                    "IsAlone",
                    "Title",
                    "HasCabin",
                    "Deck",
                    "LogFare",
                    "FarePerPerson"
                ]
            ],
            hide_index=True
        )


# =====================================================
# 17. TOPLU CSV TAHMİNİ
# =====================================================

def render_batch_prediction():

    st.subheader(
        "Batch Prediction — CSV"
    )

    st.info(
        "Birden fazla yolcunun bilgilerini CSV "
        "olarak yükleyip toplu tahmin üretebilirsiniz."
    )

    model, metadata = load_saved_model()

    if model is None:

        st.info(
            "Önce model eğitip kaydedin."
        )

        return

    st.write(
        "Gerekli Sütunlar:",
        RAW_FEATURES
    )

    uploaded = st.file_uploader(
        "Yolcu CSV Dosyası",
        type=["csv"]
    )

    if uploaded is None:

        return

    try:

        data = pd.read_csv(uploaded)

    except Exception as error:

        st.error(
            f"CSV okunamadı: {error}"
        )

        return

    missing_columns = [
        column
        for column in RAW_FEATURES
        if column not in data.columns
    ]

    if missing_columns:

        st.error(
            f"Eksik sütunlar: {missing_columns}"
        )

        return

    if data.empty:

        st.error(
            "CSV dosyasında gözlem bulunamadı."
        )

        return

    st.dataframe(
        data.head(10)
    )

    if st.button(
        "Toplu Tahmin Oluştur"
    ):

        try:

            X = data[RAW_FEATURES].copy()

            for column in [
                "Age",
                "Fare",
                "SibSp",
                "Parch",
                "Pclass"
            ]:

                X[column] = pd.to_numeric(
                    X[column],
                    errors="raise"
                )

            for column in [
                "Name",
                "Cabin",
                "Sex",
                "Embarked"
            ]:

                X[column] = X[column].map(
                    lambda value:
                        str(value)
                        if pd.notna(value)
                        else np.nan
                )

            if (
                X[
                    [
                        "Age",
                        "Fare",
                        "SibSp",
                        "Parch"
                    ]
                ] < 0
            ).any().any():

                raise ValueError(
                    "Negatif yolcu bilgisi bulunuyor."
                )

            result = data.copy()

            result["Predicted_Survived"] = (
                model.predict(X).astype(int)
            )

            result["Survival_Probability"] = (
                get_positive_probability(
                    model, X
                )
            )

        except Exception as error:

            st.error(
                f"Tahmin oluşturulamadı: {error}"
            )

            return

        st.dataframe(result)

        st.download_button(
            "Tahmin Sonuçlarını İndir",
            result.to_csv(index=False),
            file_name="batch_predictions.csv",
            mime="text/csv"
        )


# =====================================================
# 18. KAGGLE SUBMISSION
# =====================================================

def render_kaggle_submission(df):
    """
    Kaggle test.csv dosyasında Survived etiketi yoktur.

    Bu nedenle Kaggle test.csv üzerinden yerel
    Accuracy veya F1 hesaplayamayız.

    İki seçenek sunulur:

    1. Kaydedilmiş 712 gözlemli modeli kullanmak.
    2. Model ayarları kesinleştikten sonra aynı
       Pipeline'ı 891 gözlemle yeniden eğitmek.

    İkinci model ayrı bir dosyaya kaydedilir.
    """

    st.subheader(
        "Kaggle Submission"
    )

    model, metadata = load_saved_model()

    if model is None:

        st.info(
            "Önce model eğitip kaydedin."
        )

        return

    try:

        kaggle_test = load_data(
            "test.csv"
        )

    except FileNotFoundError:

        st.error(
            "data/test.csv bulunamadı."
        )

        return

    st.metric(
        "Kaggle Test Gözlem Sayısı",
        len(kaggle_test)
    )

    st.dataframe(
        kaggle_test.head()
    )

    use_full_data = st.checkbox(
        "Model ayarları kesinleşti. "
        "891 gözlemle yeniden eğit."
    )

    if use_full_data:

        st.warning(
            "Bu seçenek yalnızca nihai model "
            "seçimi ve akademik test değerlendirmesi "
            "tamamlandıktan sonra kullanılmalıdır."
        )

    if st.button(
        "Submission CSV Oluştur"
    ):

        if use_full_data:

            if metadata.get("test_score") is None:

                st.error(
                    "Önce nihai holdout test "
                    "değerlendirmesini tamamlayın."
                )

                return

            kaggle_model = clone(model)

            with st.spinner(
                "Model 891 gözlemle eğitiliyor..."
            ):

                kaggle_model.fit(
                    df[RAW_FEATURES],
                    df["Survived"].astype(int)
                )

            joblib.dump(
                kaggle_model,
                KAGGLE_MODEL_PATH
            )

        else:

            kaggle_model = model

        predictions = kaggle_model.predict(
            kaggle_test[RAW_FEATURES]
        )

        submission = pd.DataFrame({
            "PassengerId":
                kaggle_test["PassengerId"],

            "Survived":
                predictions.astype(int)
        })

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        submission.to_csv(
            SUBMISSION_PATH,
            index=False
        )

        st.session_state[
            "week13_submission"
        ] = submission

        st.success(
            f"Submission oluşturuldu: "
            f"{SUBMISSION_PATH}"
        )

    submission = st.session_state.get(
        "week13_submission"
    )

    if submission is not None:

        st.dataframe(
            submission,
            hide_index=True
        )

        st.download_button(
            "Kaggle Submission İndir",
            submission.to_csv(index=False),
            file_name="submission.csv",
            mime="text/csv"
        )


# =====================================================
# 19. KAYDEDİLMİŞ MODEL BİLGİLERİ
# =====================================================

def render_saved_model():

    st.subheader(
        "Saved Model ve Metadata"
    )

    model, metadata = load_saved_model()

    if model is None:

        st.info(
            "Henüz kaydedilmiş model yok."
        )

        return

    st.write(
        "Model Dosyası:",
        str(MODEL_PATH)
    )

    st.metric(
        "Dosya Boyutu (KB)",
        f"{MODEL_PATH.stat().st_size / 1024:.2f}"
    )

    st.json(metadata)

    st.subheader(
        "Pipeline Adımları"
    )

    steps = pd.DataFrame([
        {
            "Step": name,
            "Class": type(step).__name__
        }
        for name, step in model.steps
    ])

    st.dataframe(
        steps,
        hide_index=True
    )

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    st.subheader(
        "Modelin Kullandığı Özellikler"
    )

    st.metric(
        "Toplam İşlenmiş Özellik",
        len(feature_names)
    )

    st.dataframe(
        pd.DataFrame({
            "Feature": feature_names
        }),
        hide_index=True
    )

    classifier = model.named_steps[
        "model"
    ]

    if hasattr(
        classifier,
        "feature_importances_"
    ):

        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance":
                classifier.feature_importances_
        })

        importance = importance.sort_values(
            "Importance",
            ascending=False
        )

        st.subheader(
            "Feature Importance"
        )

        st.dataframe(
            importance,
            hide_index=True
        )

        st.bar_chart(
            importance.head(15).set_index(
                "Feature"
            )["Importance"]
        )
        st.markdown("**Grafik nasıl yorumlanır?**")
        st.info(f"X işlenmiş özellik, Y ağacın impurity temelli önem skoru. En yüksek {importance.iloc[0]['Feature']} ({importance.iloc[0]['Importance']:.4f}). İlk 15 gösteriliyor. Önem yön veya nedensellik göstermez; ilişkili özellikler önemi paylaşabilir.")

        st.caption(
            "Ağaç tabanlı impurity importance "
            "nedensellik göstermez ve bazı özelliklere "
            "yanlı olabilir."
        )

    elif hasattr(
        classifier,
        "coef_"
    ):

        coefficients = pd.DataFrame({
            "Feature": feature_names,
            "Coefficient":
                classifier.coef_[0]
        })

        coefficients["Absolute"] = (
            coefficients["Coefficient"].abs()
        )

        coefficients = coefficients.sort_values(
            "Absolute",
            ascending=False
        )

        st.subheader(
            "Model Katsayıları"
        )

        st.dataframe(
            coefficients,
            hide_index=True
        )

        st.bar_chart(
            coefficients.head(15).set_index(
                "Feature"
            )["Coefficient"]
        )
        st.markdown("**Grafik nasıl yorumlanır?**")
        st.info(f"X işlenmiş özellik, Y model katsayısı. En büyük mutlak katsayı {coefficients.iloc[0]['Feature']} ({coefficients.iloc[0]['Coefficient']:.4f}). Logistic Regression için pozitif değer diğer özellikler sabitken yaşama log-odds'unu artırır, negatif azaltır. Ölçek ve kodlama önemlidir; katsayı doğrudan olasılık farkı değildir.")

        st.caption(
            "Katsayılar işlenmiş özellikler için "
            "log-odds değişimini temsil eder. "
            "Ölçekler ve ilişkili özellikler "
            "yorumlamayı etkileyebilir."
        )


# =====================================================
# 20. HAFTA ÖZETİ
# =====================================================

def render_summary():

    st.subheader(
        "Hafta 13 — Neyi Neden Kullandık?"
    )

    summary = [
        (
            "DummyClassifier",
            "Referans başarı oluşturmak"
        ),
        (
            "Logistic Regression",
            "Yorumlanabilir sınıflandırma"
        ),
        (
            "Decision Tree",
            "Karar kurallarını öğrenmek"
        ),
        (
            "Random Forest",
            "Ağaç tahminlerini birleştirmek"
        ),
        (
            "KNN",
            "Benzer yolculardan tahmin yapmak"
        ),
        (
            "SVM",
            "Karar sınırı öğrenmek"
        ),
        (
            "Stratified K-Fold",
            "Sınıf oranlarını koruyan validation"
        ),
        (
            "GridSearchCV",
            "Bütün parametre kombinasyonlarını denemek"
        ),
        (
            "RandomizedSearchCV",
            "Arama maliyetini kontrol etmek"
        ),
        (
            "Learning Curve",
            "Eğitim veri miktarının etkisini görmek"
        ),
        (
            "Validation Curve",
            "Hyperparameter etkisini görmek"
        ),
        (
            "Pipeline",
            "Eğitim ve tahmin tutarlılığı"
        ),
        (
            "Joblib",
            "Eğitilmiş modeli kaydetmek"
        ),
        (
            "Metadata",
            "Model eğitim bilgilerini saklamak"
        ),
        (
            "Inference",
            "Yeni yolcular için tahmin"
        ),
        (
            "Submission",
            "Kaggle tahmin dosyası üretmek"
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
        hide_index=True
    )

    st.markdown("""
    ### Bu haftada neleri yapmadık?

    - SMOTE kullanımını zorunlu tutmadık.
    - PCA kullanımını zorunlu tutmadık.
    - RFE kullanımını zorunlu tutmadık.
    - Akademik literatür taramasına başlamadık.
    - Gerçek deney yapılmadan başarı oranı üretmedik.
    - Model performansını yalnızca Accuracy ile ölçmedik.
    - Bağımsız test verisini model seçimine dahil etmedik.

    ### Bundan sonraki aşama

    1. Google Scholar literatür taraması.
    2. Kontrollü performans deneyleri.
    3. Feature Engineering katkısının ölçülmesi.
    4. Imputation yöntemlerinin karşılaştırılması.
    5. Scaling ve dönüşüm yöntemlerinin karşılaştırılması.
    6. RFE ve PCA etkisinin araştırılması.
    7. SMOTE, SMOTENC ve class_weight deneyleri.
    8. Model ve hyperparameter karşılaştırmaları.
    9. Nihai model seçimi.
    10. Bağımsız test değerlendirmesi.
    11. Akademik rapor.
    12. Ortak PowerPoint sunumu.

    Her deney için neyi neden yaptığımız,
    hangi metriğin ne kadar değiştiği ve
    yöntemin nihai modele dahil edilip edilmediği
    raporlanacaktır.
    """)


# =====================================================
# 21. STREAMLIT ANA EKRANI
# =====================================================

def render(df):

    st.title(
        "Hafta 13 — Eğitim Amaçlı Model ve Tahmin"
    )
    st.caption('Ders akışındaki yeri: Bu hafta eğitim amaçlı model seçimi, kaydetme ve tahmin yapılır. Nihai akademik model ayrı deneylerle belirlenecek.')

    with st.expander(
        "Bu haftanın amacı ve yöntem seçimleri"
    ):

        st.markdown(__doc__)

    X_train, X_test, y_train, y_test = (
        prepare_data(df)
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Toplam Gözlem",
        len(df)
    )

    c2.metric(
        "Training",
        len(X_train)
    )

    c3.metric(
        "Holdout Test",
        len(X_test)
    )

    section = st.radio(
        "Ders Bölümü",
        [
            "Model Karşılaştırması",
            "Hyperparameter Tuning",
            "Learning Curve",
            "Validation Curve",
            "Bağımsız Test",
            "Yeni Yolcu Tahmini",
            "Toplu CSV Tahmini",
            "Kaggle Submission",
            "Kaydedilmiş Model",
            "Hafta Özeti"
        ],
        horizontal=True
    )

    st.divider()

    if section == "Model Karşılaştırması":

        render_model_comparison(
            X_train,
            y_train
        )

    elif section == "Hyperparameter Tuning":

        render_tuning(
            X_train,
            y_train
        )

    elif section == "Learning Curve":

        render_learning_curve(
            X_train,
            y_train
        )

    elif section == "Validation Curve":

        render_validation_curve(
            X_train,
            y_train
        )

    elif section == "Bağımsız Test":

        render_holdout_test(
            X_test,
            y_test
        )

    elif section == "Yeni Yolcu Tahmini":

        render_single_prediction()

    elif section == "Toplu CSV Tahmini":

        render_batch_prediction()

    elif section == "Kaggle Submission":

        render_kaggle_submission(df)

    elif section == "Kaydedilmiş Model":

        render_saved_model()

    elif section == "Hafta Özeti":

        render_summary()
