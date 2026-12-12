"""Akademik deney sonuçlarını gösterir; holdout testini kullanmaz."""
from pathlib import Path
import pandas as pd
import streamlit as st
from .external_models import MODELS, SPECS, train_once

OUT = Path(__file__).resolve().parent.parent / 'outputs' / 'academic'
FILES = {'Deney sonuçları':'experiment_results.csv', 'Fold sonuçları':'fold_results.csv', 'Hyperparameter Tuning':'tuning_results.csv', 'Threshold':'threshold_results.csv', 'Kalan deneyler':'remaining_results.csv', 'Kalan fold sonuçları':'remaining_folds.csv', 'Gradient Descent Loss':'gd_loss.csv', 'Nihai test':'final_test_results.csv', 'McNemar':'mcnemar.csv', 'FamilySize — tüm modeller':'family_ablation.csv', 'FamilySize fold sonuçları':'family_ablation_folds.csv'}

GUIDE = [('E01', 'Baseline', 'Başlangıç başarısı'), ('E02', 'Imputation', 'Eksik veri'), ('E03', 'Outlier', 'Uç değer sınırlandırma'), ('E04', 'Scaling', 'Ölçeklendirme'), ('E05', 'Transformation', 'Dağılım dönüşümleri'), ('E06', 'Feature Engineering / Ablation', 'Yeni özelliklerin katkısı'), ('E07', 'Feature Selection', 'RFE ve model tabanlı seçim'), ('E08', 'PCA', 'Boyut azaltma'), ('E09', 'Sampling', 'Sınıf dengeleme'), ('E10', 'Model Comparison', 'Algoritma karşılaştırması'), ('E11', 'Learning Rate', 'Öğrenme hızı'), ('E12', 'Gradient Descent', 'Batch, SGD, Mini-Batch'), ('E13', 'Regularization', 'L1 ve L2'), ('E14', 'Tuning', 'Parametre araması'), ('E15', 'Threshold', 'Karar eşiği'), ('E16', 'Combined Model', 'Birleşik yapılandırmalar'), ('E17', 'Final Test', 'Bağımsız test'), ('E18', 'McNemar', 'Eşleştirilmiş hata oranları')]
LABELS = {'Baseline LR': 'E01 — Başlangıç LR', 'All features LR': 'E06 — Dört yeni özellikli LR', 'SMOTENC': 'E09 — Kategorik SMOTE', 'L1 corrected': 'E13 — L1 doğrulaması', 'Without FamilySize': 'E06 — FamilySize çıkarılmış LR', 'Without IsAlone': 'E06 — IsAlone çıkarılmış LR', 'Without Title': 'E06 — Title çıkarılmış LR', 'Without HasCabin': 'E06 — HasCabin çıkarılmış LR', 'Batch GD': 'E12 — Batch GD', 'SGD': 'E12 — SGD', 'Mini-Batch GD': 'E12 — Mini-Batch GD', 'Tuned LR': 'E16 — Optimize LR', 'Tuned Forest': 'E16 — Optimize Random Forest', 'Forest + MinMax': 'E16 — Forest + MinMax', 'LR + MinMax': 'E16 — LR + MinMax', 'LR + balanced': 'E16 — LR + Class Weight'}

def render(df):
    st.title('Akademik Performans Deneyleri')
    st.caption('Stratified 5-Fold CV • F1 • random_state=42')
    st.info('CV sonuçları ile nihai test sonuçları ayrı bölümlerde gösterilir. Test sonuçları model seçiminde kullanılmamalıdır.')
    st.subheader('E01–E18: Deney rehberi')
    st.dataframe(pd.DataFrame(GUIDE, columns=['Kod','Konu','Amaç']), hide_index=True)
    with st.expander('Deney isimleri ve referans modeller'):
        st.dataframe(pd.DataFrame(LABELS.items(), columns=['Orijinal isim','Açıklama']), hide_index=True)
        st.write('Baseline LR: 7 ham özellik. All features LR: aynı 7 özellik + FamilySize, IsAlone, Title, HasCabin. Referanslar bazı deneylerde yeniden eğitilir.')
    left, right = st.columns([9, 1])
    left.subheader('Akademik deneyleri çalıştır')
    with right.popover('ℹ️'):
        st.write('Deneyler 712 eğitim yolcusunda CV ile model eğitir. Tuning seçilirse parametre araması yapılır. Skorlar kaydedilir, nihai joblib dosyaları oluşturulmaz.')
    group = st.selectbox('Yeniden çalıştırılacak grup', ['İlk 28 deney','Tuning ve Threshold','Kalan 16 deney','FamilySize — 10 konfigürasyon','Tüm CV deneyleri'])
    if st.button('Seçilen deney grubunu çalıştır'):
        OUT.mkdir(parents=True, exist_ok=True)
        try:
            with st.spinner('Deneyler çalışıyor...'):
                if group in ['İlk 28 deney','Tüm CV deneyleri']:
                    from src.academic_experiments import run
                    results, folds = run(df)
                    results.to_csv(OUT / 'experiment_results.csv', index=False)
                    folds.to_csv(OUT / 'fold_results.csv', index=False)
                if group in ['Tuning ve Threshold','Tüm CV deneyleri']:
                    from src.academic_final_selection import run_selection
                    run_selection(df, OUT)
                if group in ['Kalan 16 deney','Tüm CV deneyleri']:
                    from src.academic_remaining import run as run_remaining
                    run_remaining(df, OUT, final=False)
                if group in ['FamilySize — 10 konfigürasyon','Tüm CV deneyleri']:
                    from src.academic_family_ablation import run as run_family
                    run_family(df, OUT)
            st.success('Seçilen CV deneyleri tamamlandı. Kayıtlı bağımsız test sonuçları değiştirilmedi.')
        except Exception as exc:
            st.exception(exc)
    st.divider()
    left, right = st.columns([9, 1])
    left.subheader('Nihai 5 Modeli Eğit ve Kaydet')
    with right.popover('ℹ️'):
        st.write('Önceden belirlenen sabit hiperparametrelerle 712 yolcu üzerinde fit yapılır. Tuning tekrarlanmaz. 179 bağımsız test yolcusu ve test.csv eğitim dışındadır. Hafta 13 ve Harici Test aynı Pipeline dosyalarını kullanır. Hafta 13 öğretici tuning işlemi bu dosyaların üzerine yazmaz.')
    existing = any((MODELS / f'{n}.joblib').exists() for n in SPECS)
    confirmed = not existing or st.checkbox('Mevcut nihai modellerin üzerine yazılmasını onaylıyorum')
    if st.button('Nihai 5 Modeli Eğit ve Kaydet', disabled=not confirmed):
        try:
            with st.spinner('Modeller eğitiliyor...'):
                train_once(df)
            st.session_state.pop('external_result', None)
            st.session_state.pop('external_signature', None)
            st.success('Beş model eğitildi ve kaydedildi.')
        except Exception as exc:
            st.exception(exc)
    st.dataframe(pd.DataFrame([{'Model': n, 'Durum': 'Kayıtlı' if (MODELS / f'{n}.joblib').is_file() else 'Eksik'} for n in SPECS]), hide_index=True)
    st.divider()
    section = st.radio('Deney bölümü', list(FILES), horizontal=True)
    path = OUT / FILES[section]
    if not path.exists():
        st.warning(f'Dosya bulunamadı: {path}')
        return
    data = pd.read_csv(path)
    display = data.copy()
    if "experiment" in display:
        display.insert(1, "Açıklama", display.experiment.map(LABELS).fillna(display.experiment))
    st.dataframe(display, hide_index=True)
    if section == 'Deney sonuçları':
        st.bar_chart(data.set_index('experiment')[['f1','accuracy']])
        st.subheader('Baseline F1 farkı (yüzde puan)')
        st.bar_chart(data.set_index('experiment')['delta_f1_pp'])
    elif section == 'Fold sonuçları':
        name = st.selectbox('Deney', data.experiment.unique())
        st.line_chart(data[data.experiment == name].set_index('fold')[['f1','accuracy']])
    elif section == 'Hyperparameter Tuning':
        method = st.selectbox('Arama yöntemi', data.method.unique())
        st.bar_chart(data[data.method == method].set_index('model')[['before_f1','after_f1']])
    elif section == 'Threshold':
        st.line_chart(data.set_index('threshold')['oof_f1'])
    elif section == 'Kalan deneyler':
        st.bar_chart(data.set_index('experiment')[['f1','accuracy']])
    elif section == 'FamilySize — tüm modeller':
        comparison = data.pivot(index='model', columns='family_size', values='f1').rename(columns={True:'FamilySize var',False:'FamilySize yok'})
        st.bar_chart(comparison)
        comparison['Çıkarma farkı (yp)'] = (comparison['FamilySize yok'] - comparison['FamilySize var'])*100
        st.dataframe(comparison)
        st.caption('Optimize parametreler sabit. IsAlone korunur. Ek keşifsel CV; nihai test değişmez.')
    elif section == 'FamilySize fold sonuçları':
        model = st.selectbox('Model', data.model.unique())
        st.line_chart(data[data.model == model].pivot(index='fold',columns='family_size',values='f1').rename(columns={True:'FamilySize var',False:'FamilySize yok'}))
    elif section == 'Gradient Descent Loss':
        st.line_chart(data.groupby(['epoch','method']).loss.mean().unstack())
    elif section == 'Nihai test':
        st.bar_chart(data.set_index('model')[['accuracy','f1','precision','recall']])
    elif section == 'Kalan fold sonuçları':
        st.line_chart(data.pivot(index='fold',columns='experiment',values='f1'))
    st.download_button('CSV indir', path.read_bytes(), file_name=path.name, mime='text/csv')
    st.caption('Küçük CV farkları istatistiksel üstünlük kanıtı değildir.')
