
"""
HAFTA 09 — GRADIENT DESCENT VE OPTİMİZASYON

AMAÇ:
    Makine öğrenmesi modellerinin weight ve bias
    parametrelerini nasıl öğrendiğini anlamak.

YARDIMCI DENEY:
    Age, SibSp, Parch ve Pclass özelliklerinden
    Fare değerini tahmin etmek.

NEDEN BU DENEYİ YAPIYORUZ?
    1. Gerçek veri üzerinde Gradient Descent öğrenmek.
    2. StandardScaler'ın yakınsamaya etkisini incelemek.
    3. Farklı Learning Rate değerlerini karşılaştırmak.
    4. Batch, SGD ve Mini-Batch yöntemlerini incelemek.
    5. NumPy ile yazılan modeli sklearn ile karşılaştırmak.

DEĞERLENDİRME:
    - MSE
    - RMSE
    - MAE
    - R2
    - Epoch ve Iteration sayısı
    - Convergence ve Divergence

VERİ GÜVENLİĞİ:
    Imputer ve StandardScaler yalnızca Train verisinde
    fit edilir. Bağımsız Test kümesi kullanılmaz.

AKADEMİK RAPOR:
    Deney sonuçları Hafta 13'te optimizasyon analizi
    başlığı altında değerlendirilecektir.

NOT:
    Bu deney Survived sınıflandırma modelinden bağımsızdır.
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.week04_transformations import split_data


FEATURES = ["Age", "SibSp", "Parch", "Pclass"]
TARGET = "Fare"


class GradientDescentRegression:

    def __init__(
        self,
        learning_rate=0.01,
        epochs=100,
        batch_size=None,
        tolerance=1e-8,
        random_state=42
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.tolerance = tolerance
        self.random_state = random_state

        self.weights = None
        self.bias = 0.0

        self.history = []
        self.status = ""
        self.iterations = 0

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.history = []
        self.iterations = 0

        self.status = "Maximum epoch tamamlandı"

        batch_size = self.batch_size or n_samples

        rng = np.random.default_rng(
            self.random_state
        )

        previous_loss = np.mean(
            (self.predict(X) - y) ** 2
        )

        self.history.append(previous_loss)

        for epoch in range(self.epochs):

            indices = rng.permutation(n_samples)

            for start in range(
                0, n_samples, batch_size
            ):

                batch_indices = indices[
                    start:start + batch_size
                ]

                X_batch = X[batch_indices]
                y_batch = y[batch_indices]

                n = len(X_batch)

                with np.errstate(
                    over="ignore",
                    invalid="ignore"
                ):

                    y_pred = self.predict(X_batch)

                    errors = y_pred - y_batch

                    dw = (
                        2 / n
                    ) * (X_batch.T @ errors)

                    db = (
                        2 / n
                    ) * np.sum(errors)

                    self.weights -= (
                        self.learning_rate * dw
                    )

                    self.bias -= (
                        self.learning_rate * db
                    )

                self.iterations += 1

                if (
                    not np.all(
                        np.isfinite(self.weights)
                    )
                    or not np.isfinite(self.bias)
                ):
                    self.status = "Divergence"
                    return self

            with np.errstate(
                over="ignore",
                invalid="ignore"
            ):
                predictions = self.predict(X)

                loss = np.mean(
                    (predictions - y) ** 2
                )

            if (
                not np.isfinite(loss)
                or loss > 1e20
            ):
                self.status = "Divergence"
                return self

            self.history.append(loss)

            # Basit yakınsama kontrolü:
            # Yalnızca full-batch eğitiminde.
            if batch_size >= n_samples:

                if abs(
                    previous_loss - loss
                ) < self.tolerance:

                    self.status = "Convergence"
                    break

            previous_loss = loss

        return self

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        return X @ self.weights + self.bias


def prepare_data(df, use_scaling=True):

    train, _ = split_data(df)

    X_train = train[FEATURES]
    y_train = train[TARGET].to_numpy()

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train = imputer.fit_transform(
        X_train
    )

    scaler = None

    if use_scaling:

        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            X_train
        )

    return X_train, y_train, imputer, scaler


def show_figure(fig):

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_linear_regression_lab():

    st.subheader("Linear Regression Laboratuvarı")
    st.caption('Bu bölüm Fare tahminini öğretir; Survived sınıflandırması değildir.')

    x = np.array([1, 2, 3, 4, 5])
    y = np.array([30, 40, 50, 60, 70])

    weight = st.slider(
        "Weight",
        min_value=0.0,
        max_value=20.0,
        value=5.0,
        step=0.5
    )

    bias = st.slider(
        "Bias",
        min_value=0.0,
        max_value=40.0,
        value=10.0,
        step=0.5
    )

    predictions = weight * x + bias

    errors = predictions - y

    sse = np.sum(errors ** 2)
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(errors))

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("SSE", f"{sse:.2f}")
    c2.metric("MSE", f"{mse:.2f}")
    c3.metric("RMSE", f"{rmse:.2f}")
    c4.metric("MAE", f"{mae:.2f}")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        x,
        y,
        label="Gerçek değer",
        s=80
    )

    ax.plot(
        x,
        predictions,
        label="Model tahmini"
    )

    for xi, yi, pred in zip(
        x, y, predictions
    ):

        ax.plot(
            [xi, xi],
            [yi, pred],
            linestyle="--",
            color="red"
        )

    ax.set_xlabel("Çalışma Saati")
    ax.set_ylabel("Sınav Puanı")
    ax.legend()
    ax.grid(alpha=0.2)

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X çalışma saati, Y sınav puanıdır. Noktalar gerçek puanları, çizgi tahminleri, kırmızı kesikler hataları gösterir. Çizgi noktalara yaklaştıkça hata azalır. Şu anda MAE {mae:.2f} puan, MSE {mse:.2f}; weight eğimi, bias başlangıç seviyesini değiştirir. Bu temsili deneydir.")

    st.dataframe(
        pd.DataFrame({
            "X": x,
            "Gerçek": y,
            "Tahmin": predictions,
            "Hata": errors,
            "Karesel Hata": errors ** 2
        }),
        use_container_width=True
    )


def render_gradient_lab():

    st.subheader("Gradient Descent Matematik Laboratuvarı")

    st.latex(r"L(w)=(w-3)^2")

    learning_rate = st.number_input(
        "Learning Rate",
        min_value=0.001,
        max_value=1.5,
        value=0.1,
        step=0.01,
        format="%.3f"
    )

    iterations = st.slider(
        "Iteration",
        1,
        100,
        20
    )

    initial_weight = st.slider(
        "Başlangıç Weight",
        -5.0,
        10.0,
        0.0
    )

    w = initial_weight

    records = []

    for iteration in range(iterations + 1):

        loss = (w - 3) ** 2

        gradient = 2 * (w - 3)

        records.append({
            "Iteration": iteration,
            "Weight": w,
            "Loss": loss,
            "Gradient": gradient
        })

        w -= learning_rate * gradient

        if abs(w) > 1e10:
            st.warning("Divergence oluştu.")
            break

    history = pd.DataFrame(records)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Başlangıç Loss",
        f"{history.iloc[0]['Loss']:.4f}"
    )

    c2.metric(
        "Son Loss",
        f"{history.iloc[-1]['Loss']:.4f}"
    )

    c3.metric(
        "Son Weight",
        f"{history.iloc[-1]['Weight']:.4f}"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    left = min(
        -2,
        history["Weight"].min() - 0.5
    )

    right = max(
        8,
        history["Weight"].max() + 0.5
    )

    weights = np.linspace(left, right, 400)

    ax.plot(
        weights,
        (weights - 3) ** 2,
        label="Loss Function"
    )

    ax.plot(
        history["Weight"],
        history["Loss"],
        "o--",
        label="Gradient Descent"
    )

    ax.set_xlabel("Weight")
    ax.set_ylabel("Loss")
    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"Yatay eksen weight, dikey eksen loss. Parabolün minimumu w=3 ve loss=0'dır. İşaretli noktalar ardışık güncellemeler; son weight {history.iloc[-1]['Weight']:.4f}. Minimuma yaklaşmak yakınsama, uzaklaşmak ıraksamadır. Bu fonksiyonda 0<learning rate<1 yakınsar; 0.5 tek adımda minimuma ulaşır.")

    st.line_chart(
        history.set_index("Iteration")["Loss"]
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X iterasyon, Y loss. Başlangıç {history.iloc[0]['Loss']:.4g}, son {history.iloc[-1]['Loss']:.4g}. Düşüş optimizasyonun ilerlediğini, artış kararsızlığı gösterir. Yataylaşma tek başına minimuma ulaşıldığını kanıtlamaz.")

    st.dataframe(
        history,
        use_container_width=True
    )


def render_titanic_training(df):

    st.subheader("Titanic Gradient Descent Eğitimi")

    st.info(
        "Bu deney Fare tahmini yapar. "
        "Survived sınıflandırma modelinden bağımsızdır."
    )

    use_scaling = st.checkbox(
        "StandardScaler Kullan",
        value=True
    )

    method = st.selectbox(
        "Gradient Descent Yöntemi",
        [
            "Batch Gradient Descent",
            "Stochastic Gradient Descent",
            "Mini-Batch Gradient Descent"
        ]
    )

    learning_rate = st.number_input(
        "Learning Rate",
        min_value=0.000001,
        max_value=2.0,
        value=0.01,
        step=0.001,
        format="%.6f",
        key="titanic_lr"
    )

    epochs = st.slider(
        "Epoch",
        10,
        1000,
        200,
        step=10
    )

    if method == "Batch Gradient Descent":

        batch_size = None

    elif method == "Stochastic Gradient Descent":

        batch_size = 1

    else:

        batch_size = st.selectbox(
            "Batch Size",
            [16, 32, 64, 128],
            index=1
        )

    if not st.button("Modeli Eğit"):
        return

    X, y, _, _ = prepare_data(
        df,
        use_scaling
    )

    model = GradientDescentRegression(
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size
    )

    with st.spinner("Model eğitiliyor..."):

        model.fit(X, y)

    st.write("Eğitim durumu:", model.status)

    if model.status == "Divergence":

        st.error(
            "Model yakınsamadı. Learning Rate'i "
            "azaltmayı veya StandardScaler "
            "kullanmayı dene."
        )

        if model.history:
            st.line_chart(model.history)
            st.markdown("**Grafik nasıl yorumlanır?**")
            st.info("X tamamlanan epoch (0 başlangıç), Y eğitim MSE. Grafik yalnızca kaydedilmiş sonlu değerleri içerir; taşma yapan son adım görünmeyebilir. Divergence durumunda öğrenme hızını azaltıp scaling deneyin.")

        return

    predictions = model.predict(X)

    mse = mean_squared_error(y, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y, predictions)
    r2 = r2_score(y, predictions)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Train MSE", f"{mse:.2f}")
    c2.metric("Train RMSE", f"{rmse:.2f}")
    c3.metric("Train MAE", f"{mae:.2f}")
    c4.metric("Train R²", f"{r2:.4f}")

    st.write(
        "Gerçekleşen Iteration:",
        model.iterations
    )

    st.write(
        "Tamamlanan Epoch:",
        len(model.history) - 1
    )

    st.subheader("Loss Curve")

    history = pd.DataFrame({
        "Epoch": range(len(model.history)),
        "Loss": model.history
    })

    st.line_chart(
        history.set_index("Epoch")
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X epoch, Y tüm eğitim verisindeki MSE. İlk hata {model.history[0]:.4g}, son hata {model.history[-1]:.4g}. Azalma eğitim uyumunun iyileştiğini gösterir; SGD dalgalanabilir. Bu validation başarısı değildir.")

    st.subheader("Öğrenilen Parametreler")

    weights_df = pd.DataFrame({
        "Feature": FEATURES,
        "Weight": model.weights
    })

    st.dataframe(
        weights_df,
        use_container_width=True
    )

    st.write("Bias:", model.bias)

    st.bar_chart(
        weights_df.set_index("Feature")
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"Her çubuk bir özelliğin regresyon katsayısıdır. Pozitif katsayı diğer özellikler sabitken Fare tahminini artırır, negatif azaltır. En büyük mutlak katsayı {weights_df.loc[weights_df['Weight'].abs().idxmax(), 'Feature']}. Ölçekleme {'açık: sayısal özellikler standart sapma biriminde' if use_scaling else 'kapalı: katsayı büyüklükleri farklı birimler nedeniyle doğrudan karşılaştırılamaz'}. Nedensellik göstermez.")

    st.subheader("Gerçek ve Tahmin Edilen Fare")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        y,
        predictions,
        alpha=0.5
    )

    lower = min(y.min(), predictions.min())
    upper = max(y.max(), predictions.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="red",
        label="Kusursuz Tahmin"
    )

    ax.set_xlabel("Gerçek Fare")
    ax.set_ylabel("Tahmin Edilen Fare")
    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X gerçek Fare, Y tahmin edilen Fare. Kırmızı köşegen kusursuz tahmindir; üstündeki noktalar fazla, altındakiler düşük tahmindir. Ortalama mutlak hata {mae:.2f}, R² {r2:.3f}. Bunlar eğitim verisi sonuçlarıdır; yeni yolcu başarısı değildir.")

    st.dataframe(
        pd.DataFrame({
            "Gerçek Fare": y,
            "Tahmin": predictions,
            "Residual": y - predictions
        }).head(30),
        use_container_width=True
    )

    st.caption(
        "Bu metrikler eğitim verisine aittir. "
        "Bağımsız test başarısı değildir."
    )


def render_learning_rate_comparison(df):

    st.subheader("Learning Rate Karşılaştırması")
    st.caption('Her güncellemede atılan adımın büyüklüğüdür.')

    use_scaling = st.checkbox(
        "StandardScaler Kullan",
        value=True,
        key="comparison_scaling"
    )

    rates = st.multiselect(
        "Learning Rate Değerleri",
        [
            0.00001,
            0.0001,
            0.001,
            0.01,
            0.1,
            0.5,
            1.0
        ],
        default=[0.001, 0.01, 0.1, 1.0]
    )

    epochs = st.slider(
        "Karşılaştırma Epoch",
        10,
        1000,
        200,
        step=10
    )

    if not rates:
        st.warning("En az bir değer seç.")
        return

    if not st.button("Learning Rate'leri Karşılaştır"):
        return

    X, y, _, _ = prepare_data(
        df,
        use_scaling
    )

    results = []
    curves = {}

    for lr in rates:

        model = GradientDescentRegression(
            learning_rate=lr,
            epochs=epochs
        )

        model.fit(X, y)

        curves[str(lr)] = pd.Series(
            model.history
        )

        if model.status == "Divergence":

            final_loss = np.nan

        else:

            final_loss = mean_squared_error(
                y,
                model.predict(X)
            )

        results.append({
            "Learning Rate": lr,
            "Final Train MSE": final_loss,
            "Epoch": len(model.history) - 1,
            "Durum": model.status
        })

    st.dataframe(
        pd.DataFrame(results),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    for name, values in curves.items():

        ax.plot(
            values,
            label=f"LR = {name}"
        )

    ax.set_yscale("symlog")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train MSE")
    ax.legend()
    ax.grid(alpha=0.2)

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info("Her çizgi farklı learning rate için epoch başına eğitim MSE değeridir. Düşük ve istikrarlı hata tercih edilir; yükselen veya erken kesilen eğri divergence gösterebilir (tablodaki durumla kontrol edin). Symlog ekseninde eşit görsel mesafeler eşit hata farkı değildir. Aynı epoch bütçesinde karşılaştırıyoruz.")


def render_scaling_comparison(df):

    st.subheader("StandardScaler Etkisi")

    learning_rate = st.number_input(
        "Ortak Learning Rate",
        min_value=0.000001,
        max_value=1.0,
        value=0.01,
        format="%.6f",
        key="scaling_lr"
    )

    if not st.button("Scaling Deneyini Başlat"):
        return

    results = []

    fig, ax = plt.subplots(figsize=(10, 5))

    for scaling in [False, True]:

        X, y, _, _ = prepare_data(
            df,
            scaling
        )

        model = GradientDescentRegression(
            learning_rate=learning_rate,
            epochs=200
        )

        model.fit(X, y)

        name = (
            "StandardScaler"
            if scaling
            else "Raw Features"
        )

        ax.plot(
            model.history,
            label=name
        )

        results.append({
            "Method": name,
            "Status": model.status,
            "Final Train MSE": (
                np.nan
                if model.status == "Divergence"
                else model.history[-1]
            )
        })

    ax.set_yscale("symlog")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train MSE")
    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info("X epoch, Y eğitim MSE (symlog). Raw Features ve StandardScaler çizgilerini aynı öğrenme hızında karşılaştırın. Daha hızlı düşen ve düşük kalan eğri optimizasyon avantajı gösterir; ölçekleme modelin bağımsız test başarısını tek başına kanıtlamaz. Iraksayan eğriler erken bitebilir.")

    st.dataframe(
        pd.DataFrame(results),
        use_container_width=True
    )

    st.caption(
        "Aynı Learning Rate ile optimizasyon "
        "davranışını karşılaştırıyoruz. "
        "Her yöntemin en iyi ayarını karşılaştırmıyoruz."
    )


def render_sklearn_comparison(df):

    st.subheader("Kendi Modelimiz ve Scikit-learn")

    if not st.button("Modelleri Karşılaştır"):
        return

    X, y, _, _ = prepare_data(
        df,
        use_scaling=True
    )

    custom_model = GradientDescentRegression(
        learning_rate=0.01,
        epochs=3000
    )

    custom_model.fit(X, y)

    sklearn_model = LinearRegression()

    sklearn_model.fit(X, y)

    models = {
        "Custom Gradient Descent": custom_model,
        "Scikit-learn Linear Regression": sklearn_model
    }

    results = []

    for name, model in models.items():

        if (
            name == "Custom Gradient Descent"
            and model.status == "Divergence"
        ):
            st.warning("Custom model yakınsamadı.")
            continue

        predictions = model.predict(X)

        results.append({
            "Model": name,
            "Train MSE": mean_squared_error(
                y, predictions
            ),
            "Train MAE": mean_absolute_error(
                y, predictions
            ),
            "Train R2": r2_score(
                y, predictions
            )
        })

    st.dataframe(
        pd.DataFrame(results),
        use_container_width=True
    )

    if custom_model.status != "Divergence":

        comparison = pd.DataFrame({
            "Feature": FEATURES,
            "Custom Weight": custom_model.weights,
            "Sklearn Weight": sklearn_model.coef_
        })

        st.dataframe(
            comparison,
            use_container_width=True
        )

        st.write(
            "Custom Bias:",
            custom_model.bias
        )

        st.write(
            "Sklearn Bias:",
            sklearn_model.intercept_
        )

    st.caption(
        "İki yöntemin aynı eğitim verisindeki "
        "Least Squares çözümünü karşılaştırıyoruz."
    )


def render_summary():

    st.subheader("Hafta 09 — Neyi Neden Kullandık?")

    summary = pd.DataFrame([
        [
            "Linear Regression",
            "Model öğrenme mantığını anlamak"
        ],
        [
            "MSE",
            "Türevlenebilir hata fonksiyonu"
        ],
        [
            "Gradient",
            "Parametre güncelleme yönünü belirlemek"
        ],
        [
            "Gradient Descent",
            "Hatayı iteratif olarak azaltmak"
        ],
        [
            "Learning Rate",
            "Güncelleme adımını kontrol etmek"
        ],
        [
            "StandardScaler",
            "Optimizasyonu kolaylaştırmak"
        ],
        [
            "Batch Gradient Descent",
            "Küçük veri setinde kararlı eğitim"
        ],
        [
            "SGD",
            "Tek gözlemli güncellemeyi incelemek"
        ],
        [
            "Mini-Batch",
            "Grup bazlı güncellemeyi incelemek"
        ],
        [
            "Tolerance",
            "Gereksiz iterasyonları azaltmak"
        ],
        [
            "NumPy",
            "Vektör ve matris işlemleri"
        ]
    ], columns=["Yöntem", "Kullanım Nedeni"])

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )


def render(df):

    st.title("Hafta 09 — Gradient Descent")

    st.markdown('**Amaç:** Model parametrelerinin hata azaltarak öğrenilmesini anlamak.\n\n**Neden gerekli?** Learning rate ve batch boyutu yakınsamayı etkiler.\n\n**Titanic uygulaması:** Age, SibSp, Parch ve Pclass ile Fare tahmini yapılır; bu yardımcı regresyon deneyidir.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('Buradaki MSE ve R² hayatta kalma başarısı değildir; bağımsız test kullanılmaz. Nihai sınıflandırma modelleri ayrı eğitilir.')
    st.caption('Buradaki MSE ve R² hayatta kalma başarısı değildir; bağımsız test kullanılmaz. Nihai sınıflandırma modelleri ayrı eğitilir.')

    st.markdown(
        "Model parametrelerinin nasıl öğrenildiğini "
        "ve optimizasyon yöntemlerini inceliyoruz."
    )

    selected = st.radio(
        "Ders Bölümü",
        [
            "Linear Regression",
            "Gradient Descent Laboratuvarı",
            "Titanic Model Eğitimi",
            "Learning Rate Karşılaştırması",
            "StandardScaler Etkisi",
            "Scikit-learn Karşılaştırması",
            "Hafta Özeti"
        ],
        horizontal=True
    )

    # Seçili ders için kalıcı öğretim notu (model eğitiminden bağımsız).
    ders_notlari = {'Linear Regression': ('Doğrusal regresyon, sayısal bir hedefi ağırlık ve bias ile tahmin eder. Sürekli değer tahmininde kullanılır.', 'Temsili çalışma saati–puan örneği ve Fare regresyonu öğretim içindir. Survived ikili hedef olduğundan nihai sınıflandırıcı olarak seçmedik.', 'Tahmin çizgisi gerçek noktalara yaklaştıkça hata azalır; düşük eğitim MSE tek başına genelleme kanıtı değildir.'), 'Gradient Descent Laboratuvarı': ('Gradient Descent (gradyan inişi), kayıp fonksiyonunun türevini kullanarak parametreleri günceller.', 'Basit L(w)=(w−3)² örneğiyle optimizasyonu öğreniyoruz. Nihai Random Forest ağaç bölmeleriyle öğrenir, bu gradyan inişini kullanmaz.', 'w=3 minimumdur; adımların yaklaşması yakınsama, uzaklaşması ıraksamadır.'), 'Titanic Model Eğitimi': ('Batch, SGD ve Mini-Batch yöntemleri bir güncellemede kullanılan örnek sayısına göre ayrılır.', 'Age, SibSp, Parch ve Pclass ile Fare tahmin ediyoruz. Bu yardımcı deney nihai Survived modelini seçmez.', 'MSE, MAE ve R² eğitim uyumunu; epoch ve iteration farklı güncelleme bütçelerini gösterir.'), 'Learning Rate Karşılaştırması': ('Learning rate (öğrenme hızı), gradyan yönündeki adım büyüklüğüdür.', 'Farklı hızları aynı Fare problemi üzerinde deniyoruz. Nihai Random Forest için bu hiperparametre yoktur.', 'Çok küçük hız yavaş ilerleyebilir; çok büyük hız salınım veya ıraksama yaratabilir. Sonlu ve düşük loss ile istikrarı birlikte incele.'), 'StandardScaler Etkisi': ('StandardScaler, özellikleri eğitim ortalaması ve standart sapmasıyla ölçekler.', 'Fare regresyonunda optimizasyonu karşılaştırıyoruz. Akademik LR, SVM ve KNN modellerinde standardizasyon kullanıldı; seçilen Random Forest için kullanılmadı çünkü ağaç bölmeleri ölçekten genellikle etkilenmez.', 'Aynı hedef ve eğitim koşullarında loss eğrilerini karşılaştır; ölçekleme her modelde başarı artışı garantilemez.'), 'Scikit-learn Karşılaştırması': ('Scikit-learn LinearRegression, en küçük kareler çözümüyle referans oluşturur.', 'Kendi NumPy Gradient Descent uygulamamızı doğrulamak için kullanıyoruz; sklearn LinearRegression gradyan inişiyle eğitilmek zorunda değildir. Nihai sınıflandırıcı değildir.', 'MSE ve R² farkı optimizasyonun referans çözüme ne kadar yaklaştığını gösterir.'), 'Hafta Özeti': ('Optimizasyon yöntemlerinin toplu değerlendirmesi.', 'Fare deneyi öğretim amaçlıdır; akademik sınıflandırma deneyleri ayrıdır.', 'Düşük loss, istikrar ve güncelleme maliyetini birlikte değerlendir.')}
    tanim, proje, yorum = ders_notlari[selected]
    st.markdown(f"#### { selected } — Neden bu konu var?")
    st.markdown(f"**Nedir ve ne zaman kullanılır?** {tanim}\n\n**Titanic projesinde kullanım ve seçim gerekçesi:** {proje}\n\n**Sonuçtan ne anlamalıyız?** {yorum}")

    st.divider()

    if selected == "Linear Regression":

        render_linear_regression_lab()

    elif selected == "Gradient Descent Laboratuvarı":

        render_gradient_lab()

    elif selected == "Titanic Model Eğitimi":

        render_titanic_training(df)

    elif selected == "Learning Rate Karşılaştırması":

        render_learning_rate_comparison(df)

    elif selected == "StandardScaler Etkisi":

        render_scaling_comparison(df)

    elif selected == "Scikit-learn Karşılaştırması":

        render_sklearn_comparison(df)

    else:

        render_summary()