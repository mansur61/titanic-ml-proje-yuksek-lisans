from pathlib import Path
import json
import hashlib
import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from .academic_experiments import build

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'models/external'
SPECS = {
    'LR': (LogisticRegression(C=.1,max_iter=2000),'standard'),
    'SVM': (SVC(C=10,gamma=.01,probability=True,random_state=42),'standard'),
    'KNN': (KNeighborsClassifier(n_neighbors=11,weights='distance'),'standard'),
    'Tree': (DecisionTreeClassifier(max_depth=3,min_samples_leaf=1,random_state=42),'none'),
    'Forest': (RandomForestClassifier(n_estimators=100,max_depth=10,min_samples_leaf=1,random_state=42),'none'),
}

def train_once(df):
    X, _, y, _ = train_test_split(df.drop(columns='Survived'),df.Survived,test_size=.2,stratify=df.Survived,random_state=42)
    MODELS.mkdir(parents=True,exist_ok=True)
    for name,(model,scale) in SPECS.items():
        pipe = build(model=clone(model),features=True,scale=scale)
        pipe.fit(X,y)
        joblib.dump(pipe,MODELS/f'{name}.joblib')
    (MODELS/'metadata.json').write_text(json.dumps({'training_rows':len(X),'seed':42,'sklearn':sklearn.__version__,'training_sha256':hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()},indent=2))

def predict_all(df):
    if 'Survived' in df: raise ValueError('Harici etiketsiz veri bekleniyor.')
    result=df[['PassengerId','Sex','Pclass']].copy()
    for name in SPECS:
        pipe=joblib.load(MODELS/f'{name}.joblib')
        result[name]=pipe.predict(df)
        result[name+'_score']=pipe.predict_proba(df)[:,list(pipe.classes_).index(1)]
    return result

def summarize(result):
    return pd.DataFrame([{'Model':n,'Yaşadı tahmini':int(result[n].sum()),'Öldü tahmini':int((result[n]==0).sum()),'Yaşadı %':100*result[n].mean(),'RF ile aynı tahmin %':100*(result[n]==result.Forest).mean()} for n in SPECS])

def predict_passenger(passenger, names=('Forest',)):
    row = pd.DataFrame([passenger])
    results = []
    for name in names:
        if name not in SPECS:
            raise ValueError(f'Bilinmeyen model: {name}')
        pipe = joblib.load(MODELS / f'{name}.joblib')
        prediction = int(pipe.predict(row)[0])
        score = float(pipe.predict_proba(row)[0, list(pipe.classes_).index(1)])
        results.append({'Model': name, 'Survived': prediction,
                        'Tahmin': 'Hayatta kaldı' if prediction else 'Hayatta kalmadı',
                        'Hayatta kalma skoru': score})
    return pd.DataFrame(results)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--train',action='store_true'); args=p.parse_args()
    if args.train: train_once(pd.read_csv(ROOT/'data/train.csv'))
    result=predict_all(pd.read_csv(ROOT/'data/test.csv'))
    out=ROOT/'outputs/academic'; out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/'external_all_predictions.csv',index=False)
    summarize(result).to_csv(out/'external_all_summary.csv',index=False)
    print(summarize(result).to_string(index=False))
