import streamlit as st
import pandas as pd
import hashlib
from .external_models import ROOT, MODELS, SPECS, predict_all, summarize


def render(df=None):
    left, right = st.columns([9, 1])
    left.title('Harici Test — Model Karşılaştırması')
    with right.popover('ℹ️'):
        st.write('Kayıtlı beş Pipeline yüklenir. fit yapılmaz. test.csv etiketsiz olduğundan tahmin uyumu Accuracy değildir.')
    st.info('418 yeni yolcu üzerinde kayıtlı modellerle tahmin. Gerçek Survived etiketleri olmadığından Accuracy veya F1 hesaplanmaz. Bu ekran model eğitmez.')
    path=ROOT/'data/test.csv'
    if not path.is_file():
        st.error('data/test.csv bulunamadı.'); return
    test=pd.read_csv(path)
    st.metric('Harici yolcu sayısı',len(test))
    if not all((MODELS/f'{n}.joblib').is_file() for n in SPECS):
        st.error('Kayıtlı modeller eksik.'); return
    signature = (hashlib.sha256(path.read_bytes()).hexdigest(), tuple((MODELS / f'{n}.joblib').stat().st_mtime_ns for n in SPECS))
    if st.session_state.get('external_signature') != signature:
        st.session_state.pop('external_result', None)
    if st.button('Kayıtlı 5 model ile tahmin yap'):
        try:
            st.session_state['external_result'] = predict_all(test)
            st.session_state['external_signature'] = signature
        except Exception as e:
            st.error(f'Tahmin başarısız: {e}')
    result = st.session_state.get('external_result')
    if result is None:
        st.caption('Güncel tahmin için butona basın.')
        return
    summary=summarize(result)
    st.subheader('Model tahmin dağılımları')
    st.dataframe(summary,hide_index=True)
    st.bar_chart(summary.set_index('Model')[['Yaşadı tahmini','Öldü tahmini']])
    st.subheader('Modeller arası tahmin uyumu (%)')
    st.dataframe(pd.DataFrame({a:{b:100*(result[a]==result[b]).mean() for b in SPECS} for a in SPECS}).round(2))
    name=st.selectbox('Model ayrıntısı',list(SPECS))
    st.subheader('Cinsiyet ve sınıfa göre tahminler')
    for col in ['Sex','Pclass']:
        group=result.groupby(col)[name].agg(['count','sum','mean']).rename(columns={'count':'Yolcu','sum':'Yaşadı tahmini','mean':'Tahmini yaşama oranı'})
        st.dataframe(group)
    st.subheader('Yolcu bazında tahminler')
    st.dataframe(result[['PassengerId','Sex','Pclass',*SPECS,name+'_score']],hide_index=True)
    st.download_button('Tüm tahminleri CSV indir',result.to_csv(index=False).encode(),'external_all_predictions.csv','text/csv')
    st.download_button('Model özetini CSV indir',summary.to_csv(index=False).encode(),'external_all_summary.csv','text/csv')
    st.caption('SVM predict() kararı ile kalibre edilmiş predict_proba skoru her zaman aynı eşik kararını vermeyebilir. Skorlar doğrulanmış gerçek olasılıklar değildir.')
