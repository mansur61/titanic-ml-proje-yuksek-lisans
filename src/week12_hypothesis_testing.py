"""
HAFTA 12 — HİPOTEZ TESTLERİ

AMAÇ:
Titanic veri setindeki ilişkilerin ve farklılıkların
istatistiksel olarak anlamlı olup olmadığını araştırmak.

NEDEN BU YÖNTEMLERİ KULLANIYORUZ?

- Z-Test: Popülasyon standart sapması biliniyorsa.
- One-Sample T-Test: Tek ortalamayı referansla karşılaştırmak.
- Welch T-Test: İki bağımsız grubun ortalamalarını karşılaştırmak.
- Proportion Z-Test: İki grubun oranlarını karşılaştırmak.
- Chi-Square: Kategorik değişkenler arasındaki ilişkiyi incelemek.
- Mann-Whitney U: Çarpık dağılımları sıralamalarla karşılaştırmak.
- ANOVA: Üç veya daha fazla grubun ortalamalarını karşılaştırmak.
- Kruskal-Wallis: Birden fazla grubun dağılımlarını karşılaştırmak.
- Confidence Interval: Tahmin belirsizliğini ölçmek.
- Effect Size: Farklılığın büyüklüğünü ölçmek.
- Statistical Power: Gerçek bir farkı tespit edebilme gücü.
- Multiple Testing: Çoklu hipotez testlerinde hata kontrolü.

NEDEN STANDARD SCALER, SMOTE VE IMPUTATION KULLANMIYORUZ?

Hipotez testlerinde gerçek gözlemleri inceliyoruz.
Yapay veri üretmek veya eksik değerleri doldurmak,
istatistiksel çıkarımları etkileyebilir.

Analizler yalnızca eğitim verisinde yapılır.
Bağımsız test kümesi kullanılmaz.

Hipotez testi sonuçları doğrudan model başarısı değildir.
Model performansına katkılar Cross Validation ile ölçülür.

Akademik araştırma, performans deneyleri ve nihai raporlama
Hafta 13 tamamlandıktan sonra gerçekleştirilecektir.
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.multitest import multipletests

from src.week04_transformations import split_data


# =====================================================
# 1. ORTAK FONKSİYONLAR
# =====================================================

def show_figure(fig):

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_test_result(
    statistic,
    p_value,
    alpha,
    h0,
    h1,
    statistic_name="Test Statistic"
):

    st.markdown(f"**H0:** {h0}")
    st.markdown(f"**H1:** {h1}")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        statistic_name,
        f"{statistic:.4f}"
    )

    c2.metric(
        "P-value",
        f"{p_value:.6g}"
    )

    c3.metric(
        "Alpha",
        f"{alpha:.3f}"
    )

    if not np.isfinite(p_value):

        st.warning(
            "Test sonucu hesaplanamadı."
        )

    elif p_value <= alpha:

        st.success(
            "H0 reddedilir. "
            "İstatistiksel olarak anlamlı sonuç."
        )

    else:

        st.info(
            "H0 reddedilemez. "
            "Yeterli istatistiksel kanıt bulunamadı."
        )

    st.caption(
        "H0 reddedilemedi demek, "
        "H0 kesinlikle doğrudur demek değildir."
    )


def calculate_confidence_interval(
    values,
    confidence=0.95
):

    values = pd.Series(values).dropna()

    mean = values.mean()
    se = stats.sem(values)

    lower, upper = stats.t.interval(
        confidence=confidence,
        df=len(values) - 1,
        loc=mean,
        scale=se
    )

    return mean, lower, upper


def calculate_cohens_d(group1, group2):

    n1 = len(group1)
    n2 = len(group2)

    pooled_variance = (
        (n1 - 1) * np.var(group1, ddof=1)
        + (n2 - 1) * np.var(group2, ddof=1)
    ) / (n1 + n2 - 2)

    pooled_std = np.sqrt(pooled_variance)

    if pooled_std == 0:
        return np.nan

    return (
        np.mean(group1) - np.mean(group2)
    ) / pooled_std


# =====================================================
# 2. Z-TEST
# =====================================================

def render_z_test(alpha):

    st.subheader("One-Sample Z-Test")

    st.info(
        "Popülasyon standart sapması bilindiğinde "
        "ortalama için Z-Test kullanılabilir. "
        "Bu bölüm temsili eğitim örneğidir."
    )

    sample_mean = st.number_input(
        "Örneklem Ortalaması",
        value=76.7
    )

    population_mean = st.number_input(
        "Popülasyon Ortalaması",
        value=73.2
    )

    population_std = st.number_input(
        "Popülasyon Standart Sapması",
        min_value=0.01,
        value=8.6
    )

    n = st.number_input(
        "Örneklem Sayısı",
        min_value=2,
        value=45
    )

    alternative = st.selectbox(
        "Hipotez Yönü",
        ["greater", "less", "two-sided"]
    )

    se = population_std / np.sqrt(n)

    z = (
        sample_mean - population_mean
    ) / se

    if alternative == "greater":

        p_value = stats.norm.sf(z)
        h1 = f"μ > {population_mean}"

    elif alternative == "less":

        p_value = stats.norm.cdf(z)
        h1 = f"μ < {population_mean}"

    else:

        p_value = 2 * stats.norm.sf(abs(z))
        h1 = f"μ ≠ {population_mean}"

    st.latex(
        r"Z=\frac{\bar{x}-\mu_0}{\sigma/\sqrt{n}}"
    )

    st.metric(
        "Standard Error",
        f"{se:.4f}"
    )

    show_test_result(
        z,
        p_value,
        alpha,
        f"μ = {population_mean}",
        h1,
        "Z Statistic"
    )

    limit = max(4.5, abs(z) + 0.5)

    x = np.linspace(-limit, limit, 1500)
    y = stats.norm.pdf(x)

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        x,
        y,
        label="Normal Distribution"
    )

    if alternative == "greater":

        critical = stats.norm.ppf(1 - alpha)
        mask = x >= critical

    elif alternative == "less":

        critical = stats.norm.ppf(alpha)
        mask = x <= critical

    else:

        critical = stats.norm.ppf(
            1 - alpha / 2
        )

        mask = np.abs(x) >= critical

    ax.fill_between(
        x,
        0,
        y,
        where=mask,
        color="red",
        alpha=0.3,
        label="Rejection Region"
    )

    ax.axvline(
        z,
        color="black",
        linestyle="--",
        label=f"Observed Z = {z:.3f}"
    )

    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X standart normal Z değeri, Y yoğunluk. Kırmızı alan H0 altında reddetme bölgesi (toplam alpha={alpha:.3f}); siyah kesik çizgi gözlenen Z={z:.3f}. p={p_value:.4g}: {'H0 reddedilir' if p_value<=alpha else 'H0 reddedilemez'}. Kırmızı alan p-değeri değildir.")


# =====================================================
# 3. ONE-SAMPLE T-TEST
# =====================================================

def render_one_sample_t_test(df, alpha):

    st.subheader("One-Sample T-Test — Age")

    st.info(
        "Titanic yolcularının yaş ortalamasını "
        "belirli bir referans değerle karşılaştırıyoruz. "
        "Popülasyon standart sapması bilinmediği için "
        "T-Test tercih ediyoruz."
    )

    ages = df["Age"].dropna()

    reference = st.number_input(
        "Referans Yaş Ortalaması",
        value=30.0
    )

    alternative = st.selectbox(
        "Hipotez Yönü",
        ["two-sided", "greater", "less"]
    )

    result = stats.ttest_1samp(
        ages,
        popmean=reference,
        alternative=alternative
    )

    signs = {
        "two-sided": "≠",
        "greater": ">",
        "less": "<"
    }

    st.latex(
        r"t=\frac{\bar{x}-\mu_0}{s/\sqrt{n}}"
    )

    show_test_result(
        result.statistic,
        result.pvalue,
        alpha,
        f"μ = {reference}",
        f"μ {signs[alternative]} {reference}",
        "T Statistic"
    )

    summary = pd.DataFrame({
        "Ölçüm": [
            "Gözlem Sayısı",
            "Ortalama",
            "Standart Sapma",
            "Standard Error",
            "Degrees of Freedom"
        ],
        "Değer": [
            len(ages),
            ages.mean(),
            ages.std(),
            stats.sem(ages),
            len(ages) - 1
        ]
    })

    st.dataframe(
        summary.round(4),
        hide_index=True
    )

    mean, lower, upper = (
        calculate_confidence_interval(
            ages,
            confidence=1 - alpha
        )
    )

    st.write(
        f"İki yönlü güven aralığı: "
        f"[{lower:.3f}, {upper:.3f}]"
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.histplot(
        ages,
        kde=True,
        ax=ax
    )

    ax.axvline(
        mean,
        color="green",
        label="Sample Mean"
    )

    ax.axvline(
        reference,
        color="red",
        linestyle="--",
        label="H0 Mean"
    )

    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X yaş, Y gözlem sayısı; eğri dağılımın yumuşatılmış görünümüdür. Yeşil çizgi örneklem ortalaması {mean:.2f}, kırmızı referans {reference:.2f}. Farkın anlamlılığı çizgi mesafesinden değil t-testinden anlaşılır (p={result.pvalue:.4g}).")


# =====================================================
# 4. WELCH T-TEST
# =====================================================

def render_welch_test(df, alpha):

    st.subheader("Welch T-Test — Age ve Survived")

    st.info(
        "Hayatta kalan ve kalamayan yolcuların "
        "yaş ortalamalarını karşılaştırıyoruz. "
        "Grupların varyanslarının eşit olduğunu "
        "varsaymadığımız için equal_var=False kullanıyoruz."
    )

    survived = df.loc[
        df["Survived"] == 1,
        "Age"
    ].dropna()

    not_survived = df.loc[
        df["Survived"] == 0,
        "Age"
    ].dropna()

    result = stats.ttest_ind(
        survived,
        not_survived,
        equal_var=False,
        alternative="two-sided"
    )

    show_test_result(
        result.statistic,
        result.pvalue,
        alpha,
        "İki grubun yaş ortalamaları eşittir.",
        "İki grubun yaş ortalamaları farklıdır.",
        "T Statistic"
    )

    summary = df.groupby("Survived")["Age"].agg(
        ["count", "mean", "median", "std", "var"]
    )

    st.dataframe(summary.round(4))

    d = calculate_cohens_d(
        survived,
        not_survived
    )

    difference = (
        survived.mean() - not_survived.mean()
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Ortalama Farkı",
        f"{difference:.4f}"
    )

    c2.metric(
        "Cohen's d",
        f"{d:.4f}"
    )

    # Welch güven aralığı

    n1 = len(survived)
    n2 = len(not_survived)

    a = survived.var(ddof=1) / n1
    b = not_survived.var(ddof=1) / n2

    se = np.sqrt(a + b)

    dof = (a + b) ** 2 / (
        a ** 2 / (n1 - 1)
        + b ** 2 / (n2 - 1)
    )

    critical = stats.t.ppf(
        1 - alpha / 2,
        df=dof
    )

    lower = difference - critical * se
    upper = difference + critical * se

    st.write(
        f"Ortalama farkının güven aralığı: "
        f"[{lower:.3f}, {upper:.3f}]"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4)
    )

    sns.boxplot(
        data=df,
        x="Survived",
        y="Age",
        ax=axes[0]
    )

    sns.violinplot(
        data=df,
        x="Survived",
        y="Age",
        cut=0,
        ax=axes[1]
    )

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X Survived (0 öldü, 1 yaşadı), Y yaş. Boxplot medyan, çeyrekler ve aykırı noktaları; violin genişliği yoğunluğu gösterir. Yaşayanların ortalaması {survived.mean():.2f}, ölenlerin {not_survived.mean():.2f}. Welch p={result.pvalue:.4g}; görsel örtüşme tek başına test kararı değildir.")


# =====================================================
# 5. PAIRED T-TEST
# =====================================================

def render_paired_test(alpha):

    st.subheader("Paired T-Test")

    st.info(
        "Aynı bireylerin veya cihazların önceki ve "
        "sonraki ölçümlerini karşılaştırmak için kullanılır. "
        "Titanic verisinde eşlenmiş ölçümler olmadığı için "
        "temsili sensör verisi kullanıyoruz."
    )

    before = np.array([12, 15, 13, 18, 16])
    after = np.array([10, 11, 12, 14, 13])

    data = pd.DataFrame({
        "Sensor": ["S1", "S2", "S3", "S4", "S5"],
        "Before": before,
        "After": after,
        "Difference": before - after
    })

    st.dataframe(
        data,
        hide_index=True
    )

    result = stats.ttest_rel(
        before,
        after
    )

    show_test_result(
        result.statistic,
        result.pvalue,
        alpha,
        "Ortalama ölçüm farkı sıfırdır.",
        "Ortalama ölçüm farkı sıfır değildir.",
        "T Statistic"
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    for i in range(len(before)):

        ax.plot(
            ["Before", "After"],
            [before[i], after[i]],
            marker="o",
            label=f"S{i+1}"
        )

    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"Her çizgi aynı kişinin önce/sonra ölçümüdür. Aşağı eğim azalma, yukarı eğim artış demektir. Ortalama önce {np.mean(before):.2f}, sonra {np.mean(after):.2f}; eşleştirilmiş test p={result.pvalue:.4g}. Bu temsili örnektir.")


# =====================================================
# 6. TWO-PROPORTION Z-TEST
# =====================================================

def render_proportion_test(df, alpha):

    st.subheader("Two-Proportion Z-Test")

    st.info(
        "Kadın ve erkeklerin hayatta kalma oranlarını "
        "karşılaştırıyoruz. Araştırma sorumuz iki oranla "
        "ilgili olduğu için Proportion Z-Test seçiyoruz."
    )

    female = df[df["Sex"] == "female"]
    male = df[df["Sex"] == "male"]

    successes = [
        int(female["Survived"].sum()),
        int(male["Survived"].sum())
    ]

    observations = [
        len(female),
        len(male)
    ]

    z, p_value = proportions_ztest(
        count=successes,
        nobs=observations,
        alternative="two-sided"
    )

    show_test_result(
        z,
        p_value,
        alpha,
        "Kadın ve erkeklerin hayatta kalma oranları eşittir.",
        "Hayatta kalma oranları farklıdır.",
        "Z Statistic"
    )

    female_rate = female["Survived"].mean()
    male_rate = male["Survived"].mean()

    summary = pd.DataFrame({
        "Grup": ["Kadın", "Erkek"],
        "Hayatta Kalan": successes,
        "Toplam": observations,
        "Oran": [female_rate, male_rate]
    })

    st.dataframe(
        summary.round(4),
        hide_index=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Kadın Survival Rate",
        f"{female_rate:.2%}"
    )

    c2.metric(
        "Erkek Survival Rate",
        f"{male_rate:.2%}"
    )

    c3.metric(
        "Oran Farkı",
        f"{(female_rate-male_rate)*100:.2f} yp"
    )

    st.bar_chart(
        summary.set_index("Grup")["Oran"]
    )
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X cinsiyet, Y gerçek hayatta kalma oranı (0–1). Kadın {female_rate:.2%}, erkek {male_rate:.2%}; fark {(female_rate-male_rate)*100:.2f} yüzde puan. Bu model tahmini değil, gözlenen orandır; anlamlılık oran testiyle belirlenir.")


# =====================================================
# 7. CHI-SQUARE TEST
# =====================================================

def render_chi_square(df, alpha):

    st.subheader("Chi-Square Test")

    st.info(
        "İki kategorik değişkenin bağımsız olup "
        "olmadığını araştırıyoruz. Cramér's V ile "
        "ilişkinin büyüklüğünü de değerlendiriyoruz."
    )

    feature = st.selectbox(
        "Kategorik Değişken",
        ["Sex", "Pclass", "Embarked"]
    )

    table = pd.crosstab(
        df[feature],
        df["Survived"]
    )

    chi2, p_value, dof, expected = (
        stats.chi2_contingency(
            table,
            correction=False
        )
    )

    st.latex(
        r"\chi^2=\sum\frac{(O-E)^2}{E}"
    )

    show_test_result(
        chi2,
        p_value,
        alpha,
        f"{feature} ve Survived bağımsızdır.",
        f"{feature} ve Survived ilişkilidir.",
        "Chi-Square"
    )

    n = table.to_numpy().sum()
    r, c = table.shape

    cramers_v = np.sqrt(
        chi2 / (
            n * min(r - 1, c - 1)
        )
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Degrees of Freedom",
        dof
    )

    c2.metric(
        "Cramér's V",
        f"{cramers_v:.4f}"
    )

    expected_df = pd.DataFrame(
        expected,
        index=table.index,
        columns=table.columns
    )

    contributions = (
        (table - expected_df) ** 2
        / expected_df
    )

    st.write("Observed Frequencies")
    st.dataframe(table)

    st.write("Expected Frequencies")
    st.dataframe(expected_df.round(3))

    st.write("Chi-Square Contributions")
    st.dataframe(contributions.round(3))

    if (expected < 5).any():

        st.warning(
            "Bazı beklenen frekanslar 5'in altında. "
            "Chi-Square varsayımları kontrol edilmeli."
        )

    if table.shape == (2, 2):

        odds_ratio, fisher_p = stats.fisher_exact(
            table.to_numpy()
        )

        st.write("Fisher Exact Test — Alternatif")

        st.write(
            f"Odds Ratio: {odds_ratio:.4f}"
        )

        st.write(
            f"P-value: {fisher_p:.6g}"
        )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4)
    )

    sns.heatmap(
        table,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[0]
    )

    sns.heatmap(
        expected_df,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        ax=axes[1]
    )

    axes[0].set_title("Observed")
    axes[1].set_title("Expected")

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info("Sol matris gerçek sayılar, sağ matris bağımsızlık varsayımında beklenen sayılardır. Aynı hücreleri karşılaştırın; büyük sapmalar ki-kare istatistiğine katkı verir. Renk ölçekleri ayrı olabilir, sayılara bakın. p ilişki kanıtını, Cramér V ilişki gücünü gösterir; nedensellik değildir.")


# =====================================================
# 8. NORMALITY VE MANN-WHITNEY U
# =====================================================

def render_nonparametric(df, alpha):

    st.subheader("Normality ve Mann-Whitney U")

    st.info(
        "Fare sağa çarpık ve uç değerlere sahiptir. "
        "Grupları sıralamalar üzerinden karşılaştırmak "
        "için Mann-Whitney U kullanıyoruz. "
        "Bu test doğrudan ortalama eşitliğini test etmez."
    )

    feature = st.selectbox(
        "Sayısal Değişken",
        ["Fare", "Age"]
    )

    group1 = df.loc[
        df["Survived"] == 1,
        feature
    ].dropna()

    group2 = df.loc[
        df["Survived"] == 0,
        feature
    ].dropna()

    normality_results = []

    for name, group in [
        ("Hayatta Kalan", group1),
        ("Hayatta Kalamayan", group2)
    ]:

        w, p = stats.shapiro(group)

        normality_results.append({
            "Grup": name,
            "Shapiro W": w,
            "P-value": p,
            "Skewness": group.skew(),
            "Normality Rejected": p <= alpha
        })

    st.write("Shapiro-Wilk Normality Test")

    st.dataframe(
        pd.DataFrame(normality_results),
        hide_index=True
    )

    st.caption(
        "Shapiro-Wilk testinde H0 normal dağılımdır. "
        "Yöntem seçimi yalnızca bu testin sonucuna "
        "göre yapılmamalıdır."
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4)
    )

    stats.probplot(
        group1,
        dist="norm",
        plot=axes[0]
    )

    stats.probplot(
        group2,
        dist="norm",
        plot=axes[1]
    )

    axes[0].set_title("Survived = 1")
    axes[1].set_title("Survived = 0")

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info("Q-Q grafiklerinde X teorik normal dağılım kuantilleri, Y gözlenen kuantillerdir. Noktalar referans çizgisine yakınsa normal dağılımla uyumlu görünür; sistematik kıvrım ve uç sapmalar uyumsuzluk belirtisidir. Sol yaşayanlar, sağ ölenler; grafik tek başına kesin normallik testi değildir.")

    result = stats.mannwhitneyu(
        group1,
        group2,
        alternative="two-sided"
    )

    show_test_result(
        result.statistic,
        result.pvalue,
        alpha,
        "İki grubun dağılımları aynıdır.",
        "İki grubun dağılımları farklıdır.",
        "U Statistic"
    )

    rank_biserial = (
        2 * result.statistic
        / (len(group1) * len(group2))
        - 1
    )

    st.metric(
        "Rank-Biserial Correlation",
        f"{rank_biserial:.4f}"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4)
    )

    sns.boxplot(
        data=df,
        x="Survived",
        y=feature,
        ax=axes[0]
    )

    sns.histplot(
        data=df,
        x=feature,
        hue="Survived",
        kde=True,
        ax=axes[1]
    )

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"Boxplot grupların medyan ve yayılımını, histogram gözlem sayısını ve KDE dağılım şeklini gösterir. {feature} için rank-biserial={rank_biserial:.3f}; işaret grup sıralamasının yönünü, mutlak değer gücünü gösterir. Mann–Whitney genel olarak dağılım/sıralama farkını inceler; yalnızca medyan testi değildir.")


# =====================================================
# 9. ANOVA VE KRUSKAL-WALLIS
# =====================================================

def render_anova(df, alpha):

    st.subheader("ANOVA — Pclass ve Age")

    st.info(
        "Üç yolcu sınıfının yaş ortalamalarını "
        "karşılaştırmak için ANOVA kullanıyoruz. "
        "Kruskal-Wallis ise grupları sıralamalar "
        "üzerinden karşılaştıran alternatiftir."
    )

    groups = [
        df.loc[
            df["Pclass"] == pclass,
            "Age"
        ].dropna()
        for pclass in [1, 2, 3]
    ]

    summary = df.groupby("Pclass")["Age"].agg(
        ["count", "mean", "median", "std", "var"]
    )

    st.dataframe(summary.round(4))

    levene = stats.levene(
        *groups,
        center="median"
    )

    st.metric(
        "Levene P-value",
        f"{levene.pvalue:.6g}"
    )

    st.caption(
        "Levene H0: Grup varyansları eşittir."
    )

    method = st.radio(
        "Test Yöntemi",
        ["ANOVA", "Kruskal-Wallis"],
        horizontal=True
    )

    if method == "ANOVA":

        result = stats.f_oneway(*groups)

        show_test_result(
            result.statistic,
            result.pvalue,
            alpha,
            "Bütün grup yaş ortalamaları eşittir.",
            "En az bir grup ortalaması farklıdır.",
            "F Statistic"
        )

        if levene.pvalue <= alpha:

            st.warning(
                "Eşit varyans varsayımı sorgulanmalıdır. "
                "Welch ANOVA değerlendirilebilir."
            )

        # Eta squared: Açıklanan varyans oranı

        all_values = np.concatenate(groups)

        grand_mean = all_values.mean()

        ss_between = sum(
            len(group)
            * (group.mean() - grand_mean) ** 2
            for group in groups
        )

        ss_total = np.sum(
            (all_values - grand_mean) ** 2
        )

        eta_squared = (
            ss_between / ss_total
            if ss_total > 0
            else np.nan
        )

        st.metric(
            "Eta Squared",
            f"{eta_squared:.4f}"
        )

    else:

        result = stats.kruskal(*groups)

        show_test_result(
            result.statistic,
            result.pvalue,
            alpha,
            "Grup dağılımları aynıdır.",
            "En az bir grup dağılımı farklıdır.",
            "H Statistic"
        )

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.boxplot(
        data=df,
        x="Pclass",
        y="Age",
        ax=ax
    )

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X bilet sınıfı, Y yaş. Kutunun orta çizgisi medyan, sınırları Q1/Q3; noktalar aykırı gözlemlerdir. Grupların merkez ve yayılımlarını karşılaştırın. Test p={result.pvalue:.4g}; anlamlılık en az bir farkı gösterir, hangi çiftin farklı olduğunu tek başına söylemez.")

    st.caption(
        "Anlamlı sonuç hangi grupların farklı "
        "olduğunu tek başına göstermez. "
        "Post-Hoc testler gerekebilir."
    )


# =====================================================
# 10. KORELASYON HİPOTEZ TESTLERİ
# =====================================================

def render_correlation_test(df, alpha):

    st.subheader("Pearson ve Spearman Testleri")

    st.info(
        "Hafta 06'da hesapladığımız korelasyon "
        "katsayılarının istatistiksel anlamlılığını "
        "araştırıyoruz. Pearson doğrusal, Spearman "
        "monoton ilişkileri değerlendirir."
    )

    data = df[["Age", "Fare"]].dropna()

    pearson = stats.pearsonr(
        data["Age"],
        data["Fare"]
    )

    spearman = stats.spearmanr(
        data["Age"],
        data["Fare"]
    )

    st.markdown("### Pearson Correlation")

    show_test_result(
        pearson.statistic,
        pearson.pvalue,
        alpha,
        "Popülasyon Pearson korelasyonu sıfırdır.",
        "Popülasyon Pearson korelasyonu sıfır değildir.",
        "Pearson r"
    )

    st.divider()

    st.markdown("### Spearman Correlation")

    show_test_result(
        spearman.statistic,
        spearman.pvalue,
        alpha,
        "Popülasyon Spearman korelasyonu sıfırdır.",
        "Popülasyon Spearman korelasyonu sıfır değildir.",
        "Spearman rho"
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.regplot(
        data=data,
        x="Age",
        y="Fare",
        scatter_kws={"alpha": 0.4},
        ci=None,
        ax=ax
    )

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X yaş, Y ücret; her nokta bir yolcu, çizgi doğrusal eğilimdir. Pearson={pearson.statistic:.3f}, Spearman={spearman.statistic:.3f}. İşaret yönü, mutlak büyüklük ilişki gücünü gösterir. Aykırı ücretler Pearson'ı etkileyebilir. Korelasyon nedensellik veya model katkısı değildir.")

    st.caption(
        "Korelasyon nedensellik anlamına gelmez."
    )


# =====================================================
# 11. CONFIDENCE INTERVAL
# =====================================================

def render_confidence_interval(df):

    st.subheader("Confidence Interval")

    st.info(
        "Sadece ortalama vermek yerine tahminimizin "
        "belirsizliğini de göstermek için güven "
        "aralığı hesaplıyoruz."
    )

    feature = st.selectbox(
        "Değişken",
        ["Age", "Fare"]
    )

    confidence = st.slider(
        "Güven Seviyesi",
        min_value=0.80,
        max_value=0.99,
        value=0.95,
        step=0.01
    )

    st.latex(
        r"CI=\bar{x}\pm t_{critical}\frac{s}{\sqrt{n}}"
    )

    results = []

    for label, group in [
        ("Tüm Yolcular", df),
        (
            "Hayatta Kalan",
            df[df["Survived"] == 1]
        ),
        (
            "Hayatta Kalamayan",
            df[df["Survived"] == 0]
        )
    ]:

        values = group[feature].dropna()

        mean, lower, upper = (
            calculate_confidence_interval(
                values,
                confidence
            )
        )

        results.append({
            "Grup": label,
            "N": len(values),
            "Mean": mean,
            "Std": values.std(),
            "Standard Error": stats.sem(values),
            "Lower": lower,
            "Upper": upper,
            "Interval Width": upper - lower
        })

    result_df = pd.DataFrame(results)

    st.dataframe(
        result_df.round(4),
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    means = result_df["Mean"].to_numpy()

    errors = np.vstack([
        means - result_df["Lower"].to_numpy(),
        result_df["Upper"].to_numpy() - means
    ])

    ax.errorbar(
        means,
        np.arange(len(result_df)),
        xerr=errors,
        fmt="o",
        capsize=6
    )

    ax.set_yticks(
        np.arange(len(result_df)),
        result_df["Grup"]
    )

    ax.set_xlabel(feature)

    ax.set_title(
        f"{confidence:.0%} Confidence Interval"
    )

    ax.grid(alpha=0.2)

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info("Her nokta grup ortalaması, yatay çizgi seçilen güven düzeyindeki ortalama güven aralığıdır. Uzun aralık daha fazla belirsizlik gösterir; bireysel yolcuların dağılım aralığı değildir. Aralıkların örtüşmesi tek başına gruplar arası hipotez testi yerine geçmez.")


# =====================================================
# 12. TYPE I VE TYPE II ERROR
# =====================================================

def render_error_types():

    st.subheader("Type I ve Type II Error")

    st.markdown("""
    **Type I Error (α):**

    Gerçekte H0 doğru olduğu halde H0'ı reddetmek.

    **Type II Error (β):**

    Gerçekte H0 yanlış olduğu halde H0'ı reddedememek.

    **Statistical Power (1 − β):**

    Belirli bir gerçek etkiyi tespit edebilme olasılığı.
    """)

    matrix = pd.DataFrame(
        [
            ["Type I Error (α)", "Doğru Karar (1 − β)"],
            ["Doğru Karar (1 − α)", "Type II Error (β)"]
        ],
        index=[
            "H0 Reddedildi",
            "H0 Reddedilemedi"
        ],
        columns=[
            "H0 Gerçekte Doğru",
            "H0 Gerçekte Yanlış"
        ]
    )

    st.dataframe(matrix)

    alpha = st.slider(
        "Alpha",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01
    )

    # Temsili Z-Test dağılımları.
    # H1 dağılımı 2.5 standart hata kaydırılmıştır.

    shift = 2.5

    critical = stats.norm.ppf(1 - alpha)

    beta = stats.norm.cdf(
        critical,
        loc=shift
    )

    x = np.linspace(-4, 7, 1000)

    h0 = stats.norm.pdf(x)
    h1 = stats.norm.pdf(x, loc=shift)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        x,
        h0,
        label="H0 Distribution"
    )

    ax.plot(
        x,
        h1,
        label="H1 Distribution"
    )

    ax.fill_between(
        x,
        0,
        h0,
        where=x >= critical,
        alpha=0.4,
        color="red",
        label="Type I Error"
    )

    ax.fill_between(
        x,
        0,
        h1,
        where=x < critical,
        alpha=0.4,
        color="orange",
        label="Type II Error"
    )

    ax.axvline(
        critical,
        linestyle="--",
        color="black",
        label="Critical Value"
    )

    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info("X test istatistiği, Y yoğunluk. H0 ve H1 eğrileri iki varsayımsal dağılımdır. Kırmızı alan Tip I hata (H0 doğruyken reddetme), turuncu Tip II hata (H1 geçerliyken reddedememe); güç 1-beta'dır. Siyah çizgi karar sınırıdır.")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Type I Error",
        f"{alpha:.2%}"
    )

    c2.metric(
        "Type II Error",
        f"{beta:.2%}"
    )

    c3.metric(
        "Statistical Power",
        f"{1-beta:.2%}"
    )

    st.caption(
        "Grafik temsili tek yönlü Z-Test örneğidir. "
        "Titanic modelinin hata oranlarını göstermez."
    )


# =====================================================
# 13. STATISTICAL POWER
# =====================================================

def render_power_analysis(alpha):

    st.subheader("Statistical Power Analysis")

    st.info(
        "Araştırmada belirli bir gerçek etkiyi "
        "tespit edebilmek için gerekli örneklem "
        "büyüklüğünü araştırıyoruz."
    )

    effect_size = st.slider(
        "Varsayılan Cohen's d",
        min_value=0.1,
        max_value=1.5,
        value=0.5,
        step=0.1
    )

    sample_size = st.slider(
        "Her Gruptaki Gözlem Sayısı",
        min_value=5,
        max_value=500,
        value=50
    )

    target_power = st.slider(
        "Hedef Statistical Power",
        min_value=0.70,
        max_value=0.95,
        value=0.80,
        step=0.05
    )

    analysis = TTestIndPower()

    power = analysis.power(
        effect_size=effect_size,
        nobs1=sample_size,
        alpha=alpha,
        ratio=1,
        alternative="two-sided"
    )

    required = analysis.solve_power(
        effect_size=effect_size,
        power=target_power,
        alpha=alpha,
        ratio=1,
        alternative="two-sided"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Statistical Power",
        f"{power:.2%}"
    )

    c2.metric(
        "Type II Error",
        f"{1-power:.2%}"
    )

    c3.metric(
        "Gerekli Grup Başına N",
        int(np.ceil(required))
    )

    max_n = max(
        500,
        int(np.ceil(required * 1.1))
    )

    sizes = np.linspace(
        5,
        max_n,
        300
    )

    powers = analysis.power(
        effect_size=effect_size,
        nobs1=sizes,
        alpha=alpha,
        ratio=1,
        alternative="two-sided"
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        sizes,
        powers,
        label="Statistical Power"
    )

    ax.axhline(
        target_power,
        linestyle="--",
        color="red",
        label="Target Power"
    )

    ax.axvline(
        required,
        linestyle="--",
        color="green",
        label="Required Sample Size"
    )

    ax.set_xlabel("Sample Size per Group")
    ax.set_ylabel("Power")
    ax.set_ylim(0, 1.05)

    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X grup başına örnek sayısı, Y istatistiksel güç. Kırmızı hedef güç {target_power:.2%}, yeşil çizgi gereken yaklaşık {np.ceil(required):.0f} kişi/grup. Bu hesap seçilen etki büyüklüğü, alpha ve eşit grup varsayımına bağlıdır; model doğruluğu değildir.")

    st.caption(
        "Bu hesaplama eşit büyüklükte iki bağımsız "
        "grup için klasik T-Test varsayımlarına dayanır."
    )


# =====================================================
# 14. MULTIPLE TESTING
# =====================================================

def render_multiple_testing(df, alpha):

    st.subheader("Multiple Testing Correction")

    st.info(
        "Birden fazla hipotez testi yapıldığında "
        "yanlış pozitif sonuç bulma riski artabilir. "
        "Bonferroni, Holm ve Benjamini-Hochberg "
        "yöntemlerini karşılaştırıyoruz."
    )

    results = []

    for feature in [
        "Sex",
        "Pclass",
        "Embarked"
    ]:

        table = pd.crosstab(
            df[feature],
            df["Survived"]
        )

        _, p, _, _ = stats.chi2_contingency(
            table,
            correction=False
        )

        results.append({
            "Feature": feature,
            "Test": "Chi-Square",
            "P-value": p
        })

    age1 = df.loc[
        df["Survived"] == 1,
        "Age"
    ].dropna()

    age0 = df.loc[
        df["Survived"] == 0,
        "Age"
    ].dropna()

    age_result = stats.ttest_ind(
        age1,
        age0,
        equal_var=False
    )

    results.append({
        "Feature": "Age",
        "Test": "Welch T-Test",
        "P-value": age_result.pvalue
    })

    fare1 = df.loc[
        df["Survived"] == 1,
        "Fare"
    ].dropna()

    fare0 = df.loc[
        df["Survived"] == 0,
        "Fare"
    ].dropna()

    fare_result = stats.mannwhitneyu(
        fare1,
        fare0,
        alternative="two-sided"
    )

    results.append({
        "Feature": "Fare",
        "Test": "Mann-Whitney U",
        "P-value": fare_result.pvalue
    })

    result_df = pd.DataFrame(results)

    method = st.selectbox(
        "Düzeltme Yöntemi",
        [
            "bonferroni",
            "holm",
            "fdr_bh"
        ]
    )

    reject, adjusted, _, _ = multipletests(
        result_df["P-value"],
        alpha=alpha,
        method=method
    )

    result_df["Adjusted P-value"] = adjusted

    result_df["Original Reject"] = (
        result_df["P-value"] <= alpha
    )

    result_df["Adjusted Reject"] = reject

    st.dataframe(
        result_df,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    plot_data = result_df.set_index("Feature")[
        ["P-value", "Adjusted P-value"]
    ]

    plot_data.plot(
        kind="bar",
        ax=ax
    )

    ax.axhline(
        alpha,
        linestyle="--",
        color="red",
        label="Alpha"
    )

    ax.set_yscale("log")
    ax.set_ylabel("P-value (Log Scale)")
    ax.legend()

    show_figure(fig)
    st.markdown("**Grafik nasıl yorumlanır?**")
    st.info(f"X özellik, Y p-değeri (log ölçek). Kırmızı çizgi alpha={alpha:.3f}; altında/eşit olan değerler reddetme ölçütünü karşılar. Düzeltme öncesi {int(result_df['Original Reject'].sum())}, sonrası {int(result_df['Adjusted Reject'].sum())} hipotez reddedildi. Çoklu test düzeltmesi yanlış keşif riskini kontrol eder; etki büyüklüğünü ölçmez.")

    st.warning(
        "Bu sonuçlara göre otomatik feature silmiyoruz. "
        "Feature Selection kararının model performansına "
        "etkisi Cross Validation ile değerlendirilmelidir."
    )


# =====================================================
# 15. HAFTA ÖZETİ
# =====================================================

def render_summary():

    st.subheader(
        "Hafta 12 — Neyi Neden Kullandık?"
    )

    summary = [
        (
            "Z-Test",
            "Bilinen popülasyon standart sapması",
            "Temsili eğitim örneği"
        ),
        (
            "One-Sample T-Test",
            "Tek ortalamayı referansla karşılaştırmak",
            "Age"
        ),
        (
            "Welch T-Test",
            "İki bağımsız ortalamayı karşılaştırmak",
            "Age / Survived"
        ),
        (
            "Paired T-Test",
            "Eşlenmiş ölçümleri karşılaştırmak",
            "Temsili sensör verisi"
        ),
        (
            "Proportion Z-Test",
            "İki oranı karşılaştırmak",
            "Sex / Survived"
        ),
        (
            "Chi-Square",
            "Kategorik bağımsızlık testi",
            "Sex, Pclass, Embarked"
        ),
        (
            "Mann-Whitney U",
            "Sıralama ve dağılım karşılaştırması",
            "Fare / Survived"
        ),
        (
            "ANOVA",
            "Birden fazla grup ortalaması",
            "Age / Pclass"
        ),
        (
            "Kruskal-Wallis",
            "Birden fazla grup dağılımı",
            "Age / Pclass"
        ),
        (
            "Pearson / Spearman",
            "Korelasyon anlamlılığı",
            "Age / Fare"
        ),
        (
            "Confidence Interval",
            "Tahmin belirsizliği",
            "Age, Fare"
        ),
        (
            "Effect Size",
            "İlişkinin ve farkın büyüklüğü",
            "Cohen's d, Cramér's V"
        ),
        (
            "Statistical Power",
            "Gerçek farkı tespit etme gücü",
            "Örneklem büyüklüğü analizi"
        ),
        (
            "Multiple Testing",
            "Çoklu hipotezlerde hata kontrolü",
            "Feature / Survived"
        )
    ]

    st.dataframe(
        pd.DataFrame(
            summary,
            columns=[
                "Yöntem",
                "Kullanım Nedeni",
                "Uygulama"
            ]
        ),
        hide_index=True
    )

    st.markdown("""
    ### Neleri yapmadık?

    - Hipotez testlerinden önce StandardScaler uygulamadık.
    - SMOTE ile yapay gözlem üretmedik.
    - Eksik değerleri medyanla doldurmadık.
    - P-value üzerinden otomatik feature silmedik.
    - Bağımsız test verisini kullanmadık.
    - İstatistiksel anlamlılığı model başarısı olarak yorumlamadık.

    ### Neden?

    Bu haftanın amacı istatistiksel çıkarım yöntemlerini
    öğrenmektir. Model optimizasyonu ve akademik deneyler
    bütün dersler tamamlandıktan sonra gerçekleştirilecektir.

    ### Sınırlılıklar

    Titanic yolcuları rastgele seçilmiş bağımsız bir
    popülasyon örneklemi olmayabilir.

    Aynı ailedeki veya aynı bileti paylaşan yolcuların
    gözlemleri birbirine bağımlı olabilir.

    Eksik yaş değerlerinin çıkarılması da sonuçları
    etkileyebilir.

    Bu nedenle sonuçlar eğitim amaçlı ve keşifsel
    istatistiksel analiz olarak değerlendirilmelidir.
    """)


# =====================================================
# 16. STREAMLIT ANA EKRANI
# =====================================================

def render(df):

    st.title(
        "Hafta 12 — Hipotez Testleri"
    )
    st.caption('Ders akışındaki yeri: İstatistiksel anlamlılık model başarısıyla aynı değildir; akademik karşılaştırmalar derslerden sonra yapılacak.')

    with st.expander(
        "Bu haftanın amacı ve yöntem seçimleri"
    ):

        st.markdown(__doc__)

    train, test = split_data(df)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Toplam Veri",
        len(df)
    )

    c2.metric(
        "Kullanılan Eğitim Verisi",
        len(train)
    )

    c3.metric(
        "Ayrılan Test Verisi",
        len(test)
    )

    st.caption(
        "Bütün Titanic hipotez testleri eğitim verisi "
        "üzerinde gerçekleştirilir."
    )

    alpha = st.select_slider(
        "Anlamlılık Seviyesi (Alpha)",
        options=[
            0.001,
            0.01,
            0.05,
            0.10
        ],
        value=0.05
    )

    section = st.radio(
        "Ders Bölümü",
        [
            "Z-Test",
            "One-Sample T-Test",
            "Welch T-Test",
            "Paired T-Test",
            "Two-Proportion Z-Test",
            "Chi-Square",
            "Normality ve Mann-Whitney",
            "ANOVA ve Kruskal-Wallis",
            "Korelasyon Testleri",
            "Confidence Interval",
            "Type I ve Type II Error",
            "Statistical Power",
            "Multiple Testing",
            "Hafta Özeti"
        ],
        horizontal=True
    )

    # Seçili ders için kalıcı öğretim notu (model eğitiminden bağımsız).
    ders_notlari = {'Z-Test': ('Z-Test: popülasyon standart sapması bilinen ortalamayı referansla sınar.', 'Temsili örnektir; Titanic yaş ortalamasında popülasyon sapması bilinmediği için t-testi kullanılır.', 'Z istatistiği reddetme bölgesine düşerse H0 reddedilir.'), 'One-Sample T-Test': ('One-Sample T-Test: bilinmeyen popülasyon sapmasında örneklem ortalamasını referansla karşılaştırır.', 'Age ile seçilen referans yaş karşılaştırılır; nihai modelde bir dönüşüm değildir.', 'p≤alpha ise H0 reddedilir; farkın büyüklüğünü de incele.'), 'Welch T-Test': ('Welch T-Test: bağımsız iki grubun ortalamasını eşit varyans varsaymadan karşılaştırır.', 'Yaşadı ve öldü gruplarının yaş ortalamaları incelenir; özellik seçimi yalnızca p-değerine bağlanmaz.', 'Ortalama farkı, Cohen d ve p-değerini birlikte değerlendir.'), 'Paired T-Test': ('Paired T-Test: aynı birimlerin eşleşmiş önce-sonra ölçümlerini karşılaştırır.', 'Temsili eşleşmiş örnek kullanılır; Titanic yaşadı/öldü grupları eşleşmiş olmadığından burada Welch tercih edilir.', 'Farkların ortalaması ve p-değeri önemlidir.'), 'Two-Proportion Z-Test': ('Two-Proportion Z-Test: iki bağımsız grubun oranlarını karşılaştırır.', 'Kadın ve erkek hayatta kalma oranları incelenir; model eğitmez.', 'Oran farkı ve p-değerini birlikte oku; nedensellik çıkarma.'), 'Chi-Square': ('Chi-Square: kategorik değişkenlerin bağımsızlığını sınar. Cramér V ilişkinin büyüklüğünü ölçer.', 'Titanic kategorileri ile Survived ilişkisi incelenir; tek başına özellik seçimi için yeterli değildir.', 'Gözlenen ve beklenen frekans farklarını, p ve etki büyüklüğünü incele.'), 'Normality ve Mann-Whitney': ('Normality testleri dağılım uyumunu, Mann-Whitney U bağımsız grupların sıralamalarını inceler.', 'Age/Fare gibi değişkenler incelenir; normal olmamak tek başına dönüşüm zorunluluğu değildir.', 'Q-Q sapmaları ve p-değerini birlikte oku; Mann-Whitney her durumda medyan testi değildir.'), 'ANOVA ve Kruskal-Wallis': ('ANOVA üç veya daha fazla grup ortalamasını, Kruskal-Wallis sıralama dağılımlarını karşılaştırır.', 'Pclass gruplarında yaş incelenir; bu analiz modelin hiperparametresi değildir.', 'Anlamlı sonuç en az bir grup farkına işaret eder; hangi grup için ek karşılaştırma gerekir.'), 'Korelasyon Testleri': ('Korelasyon testleri Pearson veya Spearman ilişkisinin sıfırdan farklı olup olmadığını sınar.', 'Age ve Fare ilişkisi araştırılır; düşük korelasyon özelliği otomatik silme nedeni değildir.', 'Katsayının yönü, büyüklüğü ve p-değeri farklı bilgiler verir.'), 'Confidence Interval': ('Confidence Interval (güven aralığı), tahmin belirsizliğini gösterir.', 'Yaş gibi ölçümlerin ortalamasını belirsizlikle raporlarız; modelin tahmin doğruluğu değildir.', 'Dar aralık daha hassas tahmin demektir; %95 güven yöntemin uzun dönem kapsama oranıdır.'), 'Type I ve Type II Error': ('Tip I hata doğru H0 reddi, Tip II hata yanlış H0 reddedilememesidir.', 'Hipotez testi kararlarını anlamak için kullanılır; sınıflandırmadaki FP/FN ile birebir aynı değildir.', 'Alpha ve beta arasındaki ilişkiyi örneklem ve etki büyüklüğüyle birlikte düşün.'), 'Statistical Power': ('Statistical Power (istatistiksel güç), belirli alternatif doğruyken H0 reddetme olasılığıdır.', 'Örneklem ihtiyacını öğretir; Titanic verisini yapay olarak artırmak için kullanılmaz.', 'Etki büyüklüğü, örneklem ve alpha güç eğrisini değiştirir.'), 'Multiple Testing': ('Multiple Testing, çok sayıda testin yanlış pozitif riskini kontrol eder.', 'Bonferroni, Holm ve FDR düzeltmeleri karşılaştırılır; model özelliklerini doğrudan seçmez.', 'Ham ve düzeltilmiş p-değerleriyle hangi sonuçların anlamlı kaldığını incele.'), 'Hafta Özeti': ('İstatistiksel çıkarım yöntemlerinin özeti.', 'Gerçek eğitim gözlemleri kullanılır; SMOTE ve imputation uygulanmaz. Akademik model karşılaştırmasında eşleşmiş hatalar için McNemar testi ayrıca değerlendirilebilir.', 'Anlamlılık, etki büyüklüğü ve model başarısı farklı kavramlardır.')}
    tanim, proje, yorum = ders_notlari[section]
    st.markdown(f"#### { section } — Neden bu konu var?")
    st.markdown(f"**Nedir ve ne zaman kullanılır?** {tanim}\n\n**Titanic projesinde kullanım ve seçim gerekçesi:** {proje}\n\n**Sonuçtan ne anlamalıyız?** {yorum}")

    st.divider()

    if section == "Z-Test":

        render_z_test(alpha)

    elif section == "One-Sample T-Test":

        render_one_sample_t_test(
            train,
            alpha
        )

    elif section == "Welch T-Test":

        render_welch_test(
            train,
            alpha
        )

    elif section == "Paired T-Test":

        render_paired_test(alpha)

    elif section == "Two-Proportion Z-Test":

        render_proportion_test(
            train,
            alpha
        )

    elif section == "Chi-Square":

        render_chi_square(
            train,
            alpha
        )

    elif section == "Normality ve Mann-Whitney":

        render_nonparametric(
            train,
            alpha
        )

    elif section == "ANOVA ve Kruskal-Wallis":

        render_anova(
            train,
            alpha
        )

    elif section == "Korelasyon Testleri":

        render_correlation_test(
            train,
            alpha
        )

    elif section == "Confidence Interval":

        render_confidence_interval(train)

    elif section == "Type I ve Type II Error":

        render_error_types()

    elif section == "Statistical Power":

        render_power_analysis(alpha)

    elif section == "Multiple Testing":

        render_multiple_testing(
            train,
            alpha
        )

    elif section == "Hafta Özeti":

        render_summary()