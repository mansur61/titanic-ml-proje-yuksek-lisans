
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


def get_class_distribution(df):
    counts = df["Survived"].value_counts().sort_index()
    percentages = counts / len(df) * 100

    return pd.DataFrame({
        "Frekans": counts,
        "Yüzde": percentages.round(2)
    })


def render(df):

    st.title("Hafta 01 - Veriyi Tanıma")
    st.caption('Ders akışındaki yeri: Bu hafta veri tanıma yapılır; model eğitimi Hafta 10’da başlayacak.')

    st.markdown('**Amaç:** Verinin yapısını ve hedef değişkeni tanımak.\n\n**Neden gerekli?** Model kurmadan önce hangi bilgilerin mevcut olduğunu ve sınıfların dağılımını bilmeliyiz.\n\n**Titanic uygulaması:** Ham train.csv incelenir; bu hafta model eğitilmez.')
    with st.popover("ℹ️ Model eğitimine katkısı"):
        st.write('Sınıf dağılımı, sonraki değerlendirme ve örnekleme deneylerine temel oluşturur.')
    st.caption('Sınıf dağılımı, sonraki değerlendirme ve örnekleme deneylerine temel oluşturur.')

    st.markdown("""
    Titanic projemiz bir denetimli öğrenme
    ve ikili sınıflandırma problemidir.

    Amacımız yolcuların özelliklerinden
    hayatta kalma durumlarını tahmin etmektir.
    """)

    # 1. Veri setinin boyutu

    st.header("1. Veri Setinin Boyutu")

    col1, col2, col3 = st.columns(3)

    col1.metric("Gözlem Sayısı", df.shape[0])
    col2.metric("Sütun Sayısı", df.shape[1])
    col3.metric(
        "Gerçek Etiketlere Göre Hayatta Kalma Oranı",
        f"%{df['Survived'].mean() * 100:.2f}",
        help="Ham train.csv içindeki Survived=1 etiketlerinin oranı; model tahmini veya Accuracy değildir."
    )

    st.caption(f"{int(df['Survived'].eq(1).sum())} / {int(df['Survived'].count())} etiketli yolcu hayatta kalmıştır. Bu oran model eğitimi sonucu değildir.")

    # 2. Ham veri seti

    st.header("2. Ham Veri Seti")

    row_count = st.slider(
        "Gösterilecek satır sayısı",
        5, len(df), 10
    )

    st.dataframe(df.head(row_count))

    # 3. Veri türleri

    st.header("3. Veri Türleri")

    types = df.dtypes.astype(str).reset_index()
    types.columns = ["Sütun", "Python Veri Türü"]

    st.dataframe(types)

    st.info("""
    Python veri türü ile istatistiksel
    veri türü aynı şey değildir.

    Örneğin Pclass sayısal görünmesine rağmen
    ordinal kategorik bir değişkendir.
    """)

    # 4. Vektör ve matris

    st.header("4. Vektör ve Matris")

    vector = df["Age"].head(3).to_numpy()
    matrix = df[["Age", "Fare"]].head(3).to_numpy()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Yaş Vektörü")
        st.write(vector)
        st.write("Boyut:", vector.shape)

    with col2:
        st.subheader("Yaş ve Ücret Matrisi")
        st.write(matrix)
        st.write("Boyut:", matrix.shape)

    # 5. Feature ve Target

    st.header("5. Feature ve Target")

    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Features (X)")
        st.write("Boyut:", X.shape)
        st.dataframe(X.head())

    with col2:
        st.subheader("Target (y)")
        st.write("Boyut:", y.shape)
        st.dataframe(y.head())

    # 6. Frekans ve oran

    st.header("6. Frekans ve Oran")

    distribution = get_class_distribution(df)

    st.dataframe(distribution)

    st.latex(r"P(x)=\frac{f_x}{n}")

    st.latex(r"Yüzde=\frac{f_x}{n}\times100")

    # 7. Sınıf dağılımı grafiği

    st.header("7. Sınıf Dağılımı")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=df,
        x="Survived",
        order=[0, 1],
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels([
        "Hayatta Kalamadı",
        "Hayatta Kaldı"
    ])

    ax.set_ylabel("Yolcu Sayısı")
    ax.set_xlabel("Hayatta Kalma Durumu")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.info("""
    Survived kategorik olduğu için
    Bar Chart kullandık.

    Histogram sayısal değişkenlerin
    dağılımını incelemek için kullanılır.
    """)

    # 8. Dengesiz veri değerlendirmesi

    st.header("8. Dengesiz Veri Analizi")

    counts = df["Survived"].value_counts()

    imbalance_ratio = counts.max() / counts.min()

    st.metric(
        "Çoğunluk / Azınlık Oranı",
        f"{imbalance_ratio:.2f}"
    )

    st.write("""
    Sınıfların eşit olmaması tek başına
    SMOTE uygulanmasını gerektirmez.

    Model performansına göre karar vereceğiz.
    """)
