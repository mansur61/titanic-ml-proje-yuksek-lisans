import streamlit as st
from .external_models import MODELS, SPECS, predict_passenger


def render_single_prediction(*args, **kwargs):
    left, right = st.columns([9, 1])
    left.subheader('Yeni Yolcu Tahmini')
    with right.popover('ℹ️'):
        st.write('Akademik Performans Deneyleri ekranında kaydedilen modeller kullanılır. Varsayılan Random Forest, en yüksek gözlenen CV F1 değerine sahiptir. Harici Test ile aynı modellerdir; yeniden eğitim yapılmaz. Hafta 13 tuning modelleri ayrıdır.')
    labels = {'Forest':'Random Forest — Nihai model', 'LR':'Logistic Regression', 'SVM':'SVM', 'KNN':'KNN', 'Tree':'Decision Tree', 'all':'Tüm modeller'}
    selected = st.selectbox('Model', list(labels), format_func=labels.get, key='shared_model')
    names = list(SPECS) if selected == 'all' else [selected]
    if any(not (MODELS / f'{n}.joblib').is_file() for n in names):
        st.warning('Akademik Performans Deneyleri → Nihai 5 Modeli Eğit ve Kaydet butonunu kullanın.')
        return
    with st.form('shared_passenger'):
        a,b = st.columns(2)
        with a:
            sex = st.selectbox('Cinsiyet', ['male','female'])
            title = st.selectbox('Unvan', ['Mr','Mrs','Miss','Master','Dr','Rev'])
            age = st.number_input('Yaş', 0.0, 100.0, 25.0)
            pclass = st.selectbox('Yolcu sınıfı', [1,2,3])
            fare = st.number_input('Bilet ücreti', min_value=0.0, value=15.0)
        with b:
            sibsp = st.number_input('Kardeş / eş', 0, 20, 0)
            parch = st.number_input('Ebeveyn / çocuk', 0, 20, 0)
            embarked = st.selectbox('Biniş limanı', ['S','C','Q'])
            cabin = st.text_input('Kabin (bilinmiyorsa boş bırak)')
        submitted = st.form_submit_button('Hayatta kalma tahmini yap')
    if submitted:
        passenger = dict(PassengerId=0, Name=f'Example, {title}. Passenger', Sex=sex, Age=age, Pclass=pclass, Fare=fare, SibSp=sibsp, Parch=parch, Embarked=embarked, Cabin=cabin.strip() or None, Ticket='Unknown')
        try:
            result = predict_passenger(passenger, names)
            st.dataframe(result, hide_index=True)
            st.bar_chart(result.set_index('Model')['Hayatta kalma skoru'])
            st.caption('Skorlar doğrulanmış gerçek olasılıklar değildir. SVM sınıf kararı ile olasılık skoru farklı eşik davranışı gösterebilir.')
        except Exception as exc:
            st.exception(exc)
