"""
HAFTA 11 — MODEL DEĞERLENDİRME

AMAÇ:
    Eğitilen sınıflandırma modellerinin
    performansını ve hata türlerini anlamak.

NEDEN BU YÖNTEMLERİ KULLANIYORUZ?

    Confusion Matrix:
        Doğru ve yanlış tahminleri sınıf bazında görmek.

    Accuracy:
        Genel doğru tahmin oranını ölçmek.

    Precision:
        Pozitif tahminlerin güvenilirliğini ölçmek.

    Recall:
        Gerçek pozitiflerin ne kadarını yakaladığımızı görmek.

    F1:
        Precision ve Recall arasındaki dengeyi ölçmek.

    ROC-AUC:
        Modelin sınıfları ayırma yeteneğini değerlendirmek.

    Precision-Recall Curve:
        Pozitif sınıf performansını incelemek.

    Log Loss ve Brier Score:
        Olasılık tahminlerinin kalitesini ölçmek.

    Threshold:
        Modeli yeniden eğitmeden karar eşiğinin
        sınıflandırma üzerindeki etkisini görmek.

    Learning Curve:
        Veri miktarının model başarısına etkisini görmek.

    Validation Curve:
        Model karmaşıklığının başarıya etkisini görmek.

VERİ GÜVENLİĞİ:
    - Bağımsız Test kümesi kullanılmaz.
    - Out-of-Fold tahminleri kullanılır.
    - Preprocessing her Fold içerisinde fit edilir.

NOT:
    Bu hafta eğitim ve öğrenme amaçlı değerlendirme
    yapılmaktadır. Akademik araştırma ve nihai
    performans iyileştirme çalışmaları derslerin
    tamamlanmasından sonra yapılacaktır.
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    log_loss,
    brier_score_loss
)

from sklearn.model_selection import (
    cross_val_predict,
    cross_validate,
    learning_curve,
    validation_curve
)

from sklearn.tree import DecisionTreeClassifier

from src.week10_model_training import (
    create_models,
    create_pipeline,
    create_cv,
    get_training_data
)


# =====================================================
# 1. MODEL PIPELINE
# =====================================================

def get_pipeline(model_name):
    """
    Hafta 10'da oluşturduğumuz model tanımlarını
    tekrar kullanıyoruz.

    Scaling ihtiyacı algoritmaya göre belirlenir.
    """

    models = create_models()

    config = models[model_name]

    return create_pipeline(
        model=config["model"],
        use_scaling=config["scaling"],
        use_log=False,
        use_features=False
    )


# =====================================================
# 2. OUT-OF-FOLD TAHMİNLERİ
# =====================================================

@st.cache_data(show_spinner=False)
def get_oof_predictions(df, model_name):
    """
    NEDEN CROSS_VAL_PREDICT?

    Her yolcunun, kendisini eğitim sırasında
    görmemiş bir model tarafından tahmin
    edilmesini sağlamak için.

    Bağımsız Test kümesi kullanılmaz.
    """

    X, y = get_training_data(df)

    pipeline = get_pipeline(model_name)

    cv = create_cv()

    probabilities = cross_val_predict(
        estimator=pipeline,
        X=X,
        y=y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    return y.to_numpy(), probabilities


# =====================================================
# 3. DEĞERLENDİRME METRİKLERİ
# =====================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.5
):
    """
    Threshold üzerinden sınıf tahmini oluşturur.

    Accuracy, Precision, Recall ve F1:
        Sınıf tahminleri kullanılır.

    ROC-AUC, AP, Log Loss ve Brier:
        Olasılık tahminleri kullanılır.
    """

    y_pred = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0
    )

    metrics = {
        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "Precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "Specificity": specificity,

        "F1": f1_score(
            y_true, y_pred,
            zero_division=0
        ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y_true, y_pred
            ),

        "ROC-AUC": roc_auc_score(
            y_true, probabilities
        ),

        "Average Precision":
            average_precision_score(
                y_true, probabilities
            ),

        "Log Loss": log_loss(
            y_true, probabilities,
            labels=[0, 1]
        ),

        "Brier Score": brier_score_loss(
            y_true, probabilities
        )
    }

    return metrics, matrix, y_pred


# =====================================================
# 4. CONFUSION MATRIX GRAFİĞİ
# =====================================================

def plot_confusion_matrix(matrix):

    fig, ax = plt.subplots(
        figsize=(6, 4)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=[
            "0 - Öldü",
            "1 - Yaşadı"
        ],
        yticklabels=[
            "0 - Öldü",
            "1 - Yaşadı"
        ],
        ax=ax
    )

    ax.set_xlabel("Tahmin")

    ax.set_ylabel("Gerçek")

    ax.set_title("Confusion Matrix")

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# =====================================================
# 5. MODEL DEĞERLENDİRME EKRANI
# =====================================================

def render_model_metrics(
    y_true,
    probabilities
):

    st.subheader(
        "Confusion Matrix ve Model Metrikleri"
    )

    threshold = st.slider(
        "Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01
    )

    metrics, matrix, y_pred = (
        calculate_metrics(
            y_true,
            probabilities,
            threshold
        )
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{metrics['Precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{metrics['Recall']:.2%}"
    )

    c4.metric(
        "F1",
        f"{metrics['F1']:.2%}"
    )

    left, right = st.columns(2)

    with left:

        plot_confusion_matrix(matrix)
        st.markdown("**Grafik nasıl yorumlanır?**")
        st.info(f"Satırlar gerçek, sütunlar tahmin edilen sınıftır. Sol üst TN={matrix[0,0]}, sağ üst FP={matrix[0,1]} (öldüğü halde yaşadı tahmini), sol alt FN={matrix[1,0]} (yaşadığı halde öldü tahmini), sağ alt TP={matrix[1,1]}. Köşegen doğru tahminlerdir. Eşik {threshold:.2f}; eşik değişince hücreler değişir.")

    with right:

        tn, fp, fn, tp = matrix.ravel()

        st.dataframe(
            pd.DataFrame({
                "Kavram": [
                    "TN",
                    "FP",
                    "FN",
                    "TP"
                ],
                "Sayı": [
                    tn,
                    fp,
                    fn,
                    tp
                ]
            }),
            hide_index=True
        )

        st.markdown("""
        - TN: Doğru negatif
        - FP: Yanlış pozitif
        - FN: Yanlış negatif
        - TP: Doğru pozitif
        """)

    st.subheader("Bütün Metrikler")

    metrics_df = pd.DataFrame(
        list(metrics.items()),
        columns=["Metric", "Value"]
    )

    st.dataframe(
        metrics_df.round(4),
        hide_index=True
    )

    st.subheader("Classification Report")

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Öldü",
            "Yaşadı"
        ],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).T.round(4)
    )


# =====================================================
# 6. ROC CURVE
# =====================================================

def render_roc_curve(
    y_true,
    probabilities
):
    """
    NEDEN ROC?

    Farklı Threshold değerlerinde
    TPR ve FPR arasındaki ilişkiyi görmek.
    """

    st.subheader("ROC Curve ve AUC")

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probabilities,
        drop_intermediate=False
    )

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    st.metric(
        "ROC-AUC",
        f"{auc:.4f}"
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {auc:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Baseline"
    )

    ax.set_xlabel(
        "False Positive Rate"
    )

    ax.set_ylabel(
        "True Positive Rate"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X FPR (ölenlerin yanlış yaşadı tahmini oranı), Y TPR (yaşayanları yakalama oranı). Sol üst köşe idealdir; kesikli köşegen rastgele sıralama referansıdır. AUC={auc:.4f}; bu doğruluk oranı değil, sınıfları sıralayarak ayırma ölçüsüdür.")

    plt.close(fig)

    st.subheader(
        "Threshold, FPR ve TPR Değerleri"
    )

    roc_df = pd.DataFrame({
        "Threshold": thresholds,
        "FPR": fpr,
        "TPR": tpr
    })

    st.dataframe(
        roc_df.round(4),
        hide_index=True
    )


# =====================================================
# 7. PRECISION-RECALL CURVE
# =====================================================

def render_pr_curve(
    y_true,
    probabilities
):
    """
    NEDEN PR CURVE?

    Pozitif sınıfı ne kadar başarılı
    tespit ettiğimizi incelemek için.
    """

    st.subheader(
        "Precision-Recall Curve"
    )

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    ap = average_precision_score(
        y_true,
        probabilities
    )

    positive_rate = y_true.mean()

    st.metric(
        "Average Precision",
        f"{ap:.4f}"
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.step(
        recall,
        precision,
        where="post",
        label=f"AP = {ap:.4f}"
    )

    ax.axhline(
        positive_rate,
        linestyle="--",
        label="Positive Class Rate"
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X Recall, Y Precision. Sağ üst bölge iki ölçütün de yüksek olduğunu gösterir. Pozitif sınıf oranı {positive_rate:.2%}, AP={ap:.4f}. AP, precision-recall özetidir; accuracy değildir. Eşik seçerken yanlış pozitif ve kaçırılan pozitifler arasındaki dengeyi değerlendirin.")

    plt.close(fig)

    # Precision ve Recall dizilerinde
    # Threshold dizisinden bir fazla eleman vardır.

    pr_df = pd.DataFrame({
        "Threshold": thresholds,
        "Precision": precision[:-1],
        "Recall": recall[:-1]
    })

    st.dataframe(
        pr_df.round(4),
        hide_index=True
    )


# =====================================================
# 8. THRESHOLD ANALİZİ
# =====================================================

def render_threshold_analysis(
    y_true,
    probabilities
):
    """
    NEDEN THRESHOLD ANALİZİ?

    Modeli yeniden eğitmeden farklı karar
    eşiklerinin sonuçlarını gözlemlemek.

    Bu bölüm öğrenme amaçlıdır.
    Nihai Threshold seçimi yapılmaz.
    """

    st.subheader(
        "Threshold Performans Grafiği"
    )

    thresholds = np.linspace(
        0, 1, 101
    )

    results = []

    for threshold in thresholds:

        y_pred = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = (
            confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            ).ravel()
        )

        results.append({
            "Threshold": threshold,

            "Accuracy": accuracy_score(
                y_true, y_pred
            ),

            "Precision": precision_score(
                y_true, y_pred,
                zero_division=0
            ),

            "Recall": recall_score(
                y_true, y_pred,
                zero_division=0
            ),

            "F1": f1_score(
                y_true, y_pred,
                zero_division=0
            ),

            "FP": fp,

            "FN": fn
        })

    results_df = pd.DataFrame(results)

    st.line_chart(
        results_df.set_index("Threshold")[
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1"
            ]
        ]
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X karar eşiği, Y metrik skoru. Eşik yükseldikçe recall genellikle azalır (artamaz); precision ve F1 değişebilir. Bu taramada en yüksek F1 {results_df['F1'].max():.4f}, eşik {results_df.loc[results_df['F1'].idxmax(),'Threshold']:.2f}. Aynı OOF verisinde seçilen eşik bağımsız test kanıtı değildir.")

    st.subheader(
        "Threshold Değişiminin Hatalara Etkisi"
    )

    st.line_chart(
        results_df.set_index("Threshold")[
            ["FP", "FN"]
        ]
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info("X eşik, Y hata sayısı. Eşik yükseldikçe FP artamaz, FN azalmaz. Düşük eşik daha fazla yaşayanı yakalayabilir fakat yanlış yaşadı tahminini artırabilir. Hata maliyetine göre karar verilir.")

    st.dataframe(
        results_df.round(4),
        hide_index=True
    )

    st.info(
        "Threshold değiştiğinde modelin "
        "Weight ve Bias değerleri değişmez."
    )


# =====================================================
# 9. OLASILIK ANALİZİ
# =====================================================

def render_probability_analysis(
    y_true,
    probabilities
):

    st.subheader(
        "Olasılık Tahminlerinin İncelenmesi"
    )

    loss = log_loss(
        y_true,
        probabilities,
        labels=[0, 1]
    )

    brier = brier_score_loss(
        y_true,
        probabilities
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Log Loss",
        f"{loss:.4f}"
    )

    c2.metric(
        "Brier Score",
        f"{brier:.4f}"
    )

    result_df = pd.DataFrame({
        "Actual": y_true,
        "Probability": probabilities
    })

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.histplot(
        data=result_df,
        x="Probability",
        hue="Actual",
        bins=np.linspace(0, 1, 21),
        multiple="layer",
        stat="density",
        common_norm=False,
        ax=ax
    )

    ax.axvline(
        0.5,
        linestyle="--",
        label="Threshold"
    )

    ax.set_title(
        "Gerçek Sınıflara Göre Olasılıklar"
    )

    st.pyplot(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X hayatta kalma olasılığı, Y sınıf içi yoğunluk (yolcu sayısı değil). Gerçek 0 sınıfının sola, 1 sınıfının sağa yığılması iyi ayrım belirtisidir; örtüşme belirsizlik gösterir. Kesik çizgi 0.5 eşiğidir. Log Loss={log_loss(y_true, probabilities, labels=[0,1]):.4f} ve Brier={brier:.4f} için düşük değer tercih edilir.")

    plt.close(fig)

    result_df["Prediction"] = (
        result_df["Probability"] >= 0.5
    ).astype(int)

    result_df["Correct"] = (
        result_df["Actual"]
        == result_df["Prediction"]
    )

    st.dataframe(
        result_df.round(4),
        hide_index=True
    )


# =====================================================
# 10. TRAIN - VALIDATION KARŞILAŞTIRMASI
# =====================================================

def render_train_validation(
    df,
    model_name
):
    """
    NEDEN TRAIN VE VALIDATION SKORLARI?

    Overfitting ve Underfitting belirtilerini
    incelemek için.
    """

    st.subheader(
        "Train ve Validation Performansı"
    )

    if not st.button(
        "Cross Validation Çalıştır"
    ):
        return

    X, y = get_training_data(df)

    pipeline = get_pipeline(model_name)

    results = cross_validate(
        estimator=pipeline,
        X=X,
        y=y,
        cv=create_cv(),
        scoring={
            "accuracy": "accuracy",
            "f1": "f1"
        },
        return_train_score=True,
        n_jobs=-1
    )

    results_df = pd.DataFrame({
        "Fold": np.arange(
            1,
            len(results["test_f1"]) + 1
        ),

        "Train Accuracy":
            results["train_accuracy"],

        "Validation Accuracy":
            results["test_accuracy"],

        "Train F1":
            results["train_f1"],

        "Validation F1":
            results["test_f1"]
    })

    results_df["F1 Gap"] = (
        results_df["Train F1"]
        - results_df["Validation F1"]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Train F1",
        f"{results_df['Train F1'].mean():.4f}"
    )

    c2.metric(
        "Validation F1",
        f"{results_df['Validation F1'].mean():.4f}"
    )

    c3.metric(
        "F1 Gap",
        f"{results_df['F1 Gap'].mean():.4f}"
    )

    st.dataframe(
        results_df.round(4),
        hide_index=True
    )

    st.bar_chart(
        results_df.set_index("Fold")[
            ["Train F1", "Validation F1"]
        ]
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"Her fold için eğitim ve validation F1 çubukları gösterilir. Ortalama fark {results_df['F1 Gap'].mean()*100:.2f} yüzde puan. Büyük pozitif fark aşırı öğrenme belirtisi olabilir; tek başına kanıt değildir. Validation genelleme için daha anlamlıdır.")

    st.caption(
        "Büyük Train-Validation farkı "
        "overfitting belirtisi olabilir. "
        "Tek başına kesin kanıt değildir."
    )


# =====================================================
# 11. LEARNING CURVE
# =====================================================

def render_learning_curve(
    df,
    model_name
):
    """
    NEDEN LEARNING CURVE?

    Eğitim veri miktarı arttıkça
    modelin öğrenme davranışını görmek.
    """

    st.subheader("Learning Curve")

    metric = st.selectbox(
        "Değerlendirme Metriği",
        ["f1", "accuracy"]
    )

    if not st.button(
        "Learning Curve Oluştur"
    ):
        return

    X, y = get_training_data(df)

    pipeline = get_pipeline(model_name)

    with st.spinner(
        "Farklı veri miktarlarıyla eğitiliyor..."
    ):

        sizes, train_scores, val_scores = (
            learning_curve(
                estimator=pipeline,
                X=X,
                y=y,
                cv=create_cv(),
                scoring=metric,
                train_sizes=np.linspace(
                    0.2, 1.0, 5
                ),
                shuffle=True,
                random_state=42,
                n_jobs=-1,
                error_score="raise"
            )
        )

    train_mean = train_scores.mean(axis=1)

    train_std = train_scores.std(axis=1)

    val_mean = val_scores.mean(axis=1)

    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        sizes,
        train_mean,
        marker="o",
        label="Train"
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
        "Eğitim Veri Sayısı"
    )

    ax.set_ylabel(metric.upper())

    ax.set_ylim(0, 1.05)

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X eğitim örneği sayısı, Y {metric.upper()} skoru. Son noktada train={train_mean[-1]:.3f}, validation={val_mean[-1]:.3f}. Gölgeler fold standart sapmasıdır, güven aralığı değildir. Validation yükselmeye devam ediyorsa daha fazla veri faydalı olabilir; iki düşük yakın eğri yetersiz öğrenmeye işaret edebilir.")

    plt.close(fig)

    st.dataframe(
        pd.DataFrame({
            "Train Size": sizes,
            "Train Mean": train_mean,
            "Train Std": train_std,
            "Validation Mean": val_mean,
            "Validation Std": val_std
        }).round(4),
        hide_index=True
    )


# =====================================================
# 12. VALIDATION CURVE
# =====================================================

def render_validation_curve(df):
    """
    NEDEN VALIDATION CURVE?

    Decision Tree'nin max_depth parametresini
    değiştirerek model karmaşıklığının
    Train ve Validation başarısına etkisini
    gözlemlemek için.
    """

    st.subheader(
        "Validation Curve — Decision Tree"
    )

    st.write(
        "Bu bölümde Decision Tree derinliğini "
        "değiştirerek öğrenme davranışını inceliyoruz."
    )

    depths = [
        1, 2, 3, 4, 5,
        6, 8, 10, 15, 20
    ]

    if not st.button(
        "Validation Curve Oluştur"
    ):
        return

    X, y = get_training_data(df)

    pipeline = create_pipeline(
        model=DecisionTreeClassifier(
            random_state=42
        ),
        use_scaling=False
    )

    train_scores, val_scores = (
        validation_curve(
            estimator=pipeline,
            X=X,
            y=y,
            param_name="model__max_depth",
            param_range=depths,
            cv=create_cv(),
            scoring="f1",
            n_jobs=-1,
            error_score="raise"
        )
    )

    train_mean = train_scores.mean(axis=1)

    val_mean = val_scores.mean(axis=1)

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        depths,
        train_mean,
        marker="o",
        label="Train F1"
    )

    ax.plot(
        depths,
        val_mean,
        marker="o",
        label="Validation F1"
    )

    ax.set_xlabel("Max Depth")

    ax.set_ylabel("F1 Score")

    ax.set_ylim(0, 1.05)

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X ağacın maksimum derinliği, Y F1. En yüksek ortalama validation F1 {val_mean.max():.3f}, derinlik {depths[np.argmax(val_mean)]}. Derinlik artarken train yükselip validation düşüyorsa aşırı öğrenme belirtisidir. Seçim validation üzerinden yapılır.")

    plt.close(fig)

    st.dataframe(
        pd.DataFrame({
            "Max Depth": depths,
            "Train F1": train_mean,
            "Validation F1": val_mean,
            "Gap": train_mean - val_mean
        }).round(4),
        hide_index=True
    )


# =====================================================
# 13. HAFTA ÖZETİ
# =====================================================

def render_summary():

    st.subheader(
        "Hafta 11 — Neyi Neden Kullandık?"
    )

    summary = [
        (
            "Confusion Matrix",
            "Hata türlerini incelemek"
        ),
        (
            "Accuracy",
            "Genel doğruluğu ölçmek"
        ),
        (
            "Precision",
            "Pozitif tahmin güvenilirliği"
        ),
        (
            "Recall",
            "Gerçek pozitifleri yakalamak"
        ),
        (
            "Specificity",
            "Gerçek negatifleri yakalamak"
        ),
        (
            "F1",
            "Precision ve Recall dengesi"
        ),
        (
            "ROC-AUC",
            "Sınıf ayırma yeteneği"
        ),
        (
            "Average Precision",
            "Pozitif sınıf performansı"
        ),
        (
            "Log Loss",
            "Olasılık tahmin hatası"
        ),
        (
            "Brier Score",
            "Karesel olasılık hatası"
        ),
        (
            "Threshold",
            "Karar eşiğini incelemek"
        ),
        (
            "OOF Prediction",
            "Görülmemiş gözlem tahminleri"
        ),
        (
            "Learning Curve",
            "Veri miktarının etkisi"
        ),
        (
            "Validation Curve",
            "Model karmaşıklığının etkisi"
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


# =====================================================
# 14. STREAMLIT ANA EKRANI
# =====================================================

def render(df):

    st.title(
        "Hafta 11 — Model Değerlendirme"
    )

    with st.expander(
        "Bu haftanın amacı ve yöntem seçimleri"
    ):

        st.markdown(__doc__)

    models = create_models()

    model_name = st.selectbox(
        "Değerlendirilecek Model",
        [
            name for name in models
            if name != "DummyClassifier"
        ]
    )

    selected = st.radio(
        "Ders Bölümü",
        [
            "Confusion Matrix ve Metrikler",
            "ROC Curve",
            "Precision-Recall Curve",
            "Threshold Analizi",
            "Olasılık Analizi",
            "Train-Validation Karşılaştırması",
            "Learning Curve",
            "Validation Curve",
            "Hafta Özeti"
        ],
        horizontal=True
    )

    # Seçili ders için kalıcı öğretim notu (model eğitiminden bağımsız).
    ders_notlari = {'Confusion Matrix ve Metrikler': ('Confusion Matrix (karışıklık matrisi) gerçek ve tahmin edilen sınıfları sayar. Accuracy genel başarı, precision pozitif tahmin güvenilirliği, recall gerçek pozitifleri yakalama, F1 ikisinin harmonik ortalamasıdır.', 'Survived=1 pozitif sınıftır. Akademik model seçiminde F1 kullanıldı; accuracy, precision ve recall tamamlayıcıdır.', 'TN doğru öldü, FP yanlış yaşadı, FN yanlış öldü, TP doğru yaşadı. Akademik RF testinde TN=95, FP=15, FN=19, TP=50; bunlar dersin canlı OOF sonuçları değildir.'), 'ROC Curve': ('ROC eğrisi farklı eşiklerde TPR ile FPR arasındaki ilişkiyi gösterir. AUC sıralama/ayırma gücünü ölçer.', 'Akademik RF test ROC-AUC 0,8453; baseline LR 0,8427. ROC-AUC destekleyici metriktir, birincil seçim F1 idi.', 'Sol üst köşe ideal, köşegen rastgele sıralama referansıdır. AUC doğruluk oranı değildir.'), 'Precision-Recall Curve': ('Precision-Recall eğrisi pozitif sınıfı yakalama ile pozitif tahminlerin doğruluğu arasındaki değişimi gösterir.', 'Hayatta kalan azınlık sınıfını değerlendirmek için kullanılır; AP nihai seçim kriteri olarak kullanılmadı, F1 tercih edildi.', 'Yüksek recall ve precision birlikte istenir; yatay referans pozitif sınıf oranıdır. AP ile trapez PR alanı aynı olmak zorunda değildir.'), 'Threshold Analizi': ('Threshold (karar eşiği), pozitif sınıf skorunu sınıf kararına dönüştürür.', 'Akademik OOF eşik aramasında 0,50 korundu. Eşik değiştirmek yeniden eğitim değildir; bağımsız testte eşik seçilmez.', 'Eşik düşerse pozitif tahmin sayısı ve recall genellikle artar; FP de artabilir. F1 ile dengeyi incele.'), 'Olasılık Analizi': ('Olasılık analizi skor dağılımlarını, Log Loss ve Brier Score ile olasılık hatasını inceler.', 'Sınıf tahmini dışında skorların niteliğini görmek için kullanılır; nihai seçim F1 ile yapıldı.', 'Sınıf dağılımlarının ayrılması yararlıdır; düşük Log Loss/Brier iyidir. Skorların kalibre olduğu otomatik olarak varsayılmaz.'), 'Train-Validation Karşılaştırması': ('Train–Validation karşılaştırması eğitim uyumu ile görülmemiş fold başarısı arasındaki farkı ölçer.', 'Aşırı öğrenme riskini incelemek için kullanıyoruz; nihai RF seçimi akademik CV F1 üzerinden yapıldı.', 'Yüksek train ve düşük validation aşırı öğrenme belirtisi olabilir; iki düşük skor yetersiz öğrenmeye işaret edebilir.'), 'Learning Curve': ('Learning Curve, eğitim örneği sayısına göre train ve validation skorlarını gösterir.', 'Veri miktarının etkisini teşhis etmek için kullanılır; nihai model seçiminin tek ölçütü değildir.', 'Eğriler arası açıklık ve validation eğiminin son kısmı daha fazla verinin olası yararını gösterir, garanti etmez.'), 'Validation Curve': ('Validation Curve, bir hiperparametre değişirken train ve validation skorlarını gösterir.', 'Bu ders Decision Tree karmaşıklığını inceler; nihai RF parametreleri ayrı GridSearchCV ile seçildi.', 'En yüksek validation skorunu ve train-validation farkını incele; diğer parametreler sabit tutulur.'), 'Hafta Özeti': ('Model değerlendirme araçlarının özeti.', 'F1 birincil, diğer metrikler tamamlayıcıdır; ders OOF sonuçları bağımsız test değildir.', 'Tek bir metriğe bakarak kesin üstünlük çıkarma.')}
    tanim, proje, yorum = ders_notlari[selected]
    st.markdown(f"#### { selected } — Neden bu konu var?")
    st.markdown(f"**Nedir ve ne zaman kullanılır?** {tanim}\n\n**Titanic projesinde kullanım ve seçim gerekçesi:** {proje}\n\n**Sonuçtan ne anlamalıyız?** {yorum}")

    st.divider()

    # Bu bölümler kendi eğitimlerini yapar.
    # Gereksiz OOF eğitimi çalıştırmıyoruz.

    if selected == "Hafta Özeti":

        render_summary()

        return

    if selected == "Learning Curve":

        render_learning_curve(
            df, model_name
        )

        return

    if selected == "Validation Curve":

        render_validation_curve(df)

        return

    if selected == "Train-Validation Karşılaştırması":

        render_train_validation(
            df, model_name
        )

        return

    # Diğer bölümler aynı OOF tahminlerini
    # kullanır. Cache sayesinde her slider
    # değişiminde model yeniden eğitilmez.

    with st.spinner(
        "Out-of-Fold tahminleri hazırlanıyor..."
    ):

        y_true, probabilities = (
            get_oof_predictions(
                df, model_name
            )
        )

    st.caption(
        f"Model: {model_name} | "
        f"OOF gözlem sayısı: {len(y_true)} | "
        "Bağımsız Test: Kullanılmadı"
    )

    if selected == "Confusion Matrix ve Metrikler":

        render_model_metrics(
            y_true,
            probabilities
        )

    elif selected == "ROC Curve":

        render_roc_curve(
            y_true,
            probabilities
        )

    elif selected == "Precision-Recall Curve":

        render_pr_curve(
            y_true,
            probabilities
        )

    elif selected == "Threshold Analizi":

        render_threshold_analysis(
            y_true,
            probabilities
        )

    elif selected == "Olasılık Analizi":

        render_probability_analysis(
            y_true,
            probabilities
        )