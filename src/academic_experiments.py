"""Controlled Titanic experiments. All learned preprocessing is fitted within CV."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler, FunctionTransformer, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.decomposition import PCA
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score, roc_auc_score
from imblearn.pipeline import Pipeline as IP
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin, clone
class Features(BaseEstimator, TransformerMixin):
    def __init__(self, enabled=False, cap=False, group=False): self.enabled=enabled; self.cap=cap; self.group=group
    def fit(self,X,y=None):
        self.median_=X.Age.median(); self.groups_=X.groupby('Pclass').Age.median(); q=X.Fare.quantile([.25,.75]); self.upper_=q.iloc[1]+1.5*(q.iloc[1]-q.iloc[0]); return self
    def transform(self,X):
        X=X.copy()
        if self.group: X['Age']=X.Age.fillna(X.Pclass.map(self.groups_)).fillna(self.median_)
        if self.cap: X['Fare']=X.Fare.clip(upper=self.upper_)
        if self.enabled:
            X['FamilySize']=X.SibSp+X.Parch+1; X['IsAlone']=(X.FamilySize==1).astype(int); X['Title']=X.Name.str.extract(r',\s*([^.]*)\.',expand=False).fillna('Unknown'); X['HasCabin']=X.Cabin.notna().astype(int)
        return X

def build(model=None, scale='standard', age='median', transform='none', features=False, cap=False, selection=None, sample=None):
    scaler={'standard':StandardScaler(),'minmax':MinMaxScaler(),'robust':RobustScaler(),'none':'passthrough'}[scale]
    trans={'none':'passthrough','log':FunctionTransformer(np.log1p),'yeo':PowerTransformer(standardize=False),'box':Pipeline([('plus',FunctionTransformer(np.log1p, inverse_func=np.expm1)),('exp',FunctionTransformer(np.exp)),('power',PowerTransformer(method='box-cox',standardize=False))])}[transform]
    nums=['SibSp','Parch']+(['FamilySize','IsAlone','HasCabin'] if features else [])
    cats=['Sex','Embarked','Pclass']+(['Title'] if features else [])
    def num(strategy='median',t='passthrough'): return Pipeline([('impute',SimpleImputer(strategy=strategy)),('transform',t),('scale',clone(scaler) if scaler != 'passthrough' else scaler)])
    pre=ColumnTransformer([('age',num('median' if age=='group' else age),['Age']),('fare',num(t=trans),['Fare']),('num',num(),nums),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats)])
    return IP([('features',Features(features,cap,age=='group')),('pre',pre),('sample',sample if sample is not None else 'passthrough'),('select',selection if selection is not None else 'passthrough'),('model',model if model is not None else LogisticRegression(max_iter=2000))])

def run(df):
    X,hold,y,yhold=train_test_split(df.drop(columns='Survived'),df.Survived,test_size=.2,stratify=df.Survived,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    scoring={'f1':make_scorer(f1_score,zero_division=0),'precision':make_scorer(precision_score,zero_division=0),'recall':make_scorer(recall_score,zero_division=0),'accuracy':'accuracy','roc_auc':'roc_auc','balanced_accuracy':'balanced_accuracy','neg_log_loss':'neg_log_loss'}
    configs=[('E01 Dummy',dict(model=DummyClassifier(strategy='most_frequent'))),('E01 Baseline LR',{}),('E02 Mean',dict(age='mean')),('E02 Group median',dict(age='group')),('E03 Fare capping',dict(cap=True)),('E04 No scaling',dict(scale='none')),('E04 MinMax',dict(scale='minmax')),('E04 Robust',dict(scale='robust')),('E05 Log',dict(transform='log')),('E05 Box-Cox',dict(transform='box')),('E05 Yeo-Johnson',dict(transform='yeo')),('E06 Features',dict(features=True)),('E07 RFE',dict(selection=RFE(LogisticRegression(max_iter=2000),n_features_to_select=5))),('E07 Model selection',dict(selection=SelectFromModel(LogisticRegression(penalty='l1',solver='liblinear',C=1),threshold='median'))),('E08 PCA',dict(selection=PCA(n_components=.95))),('E09 SMOTE',dict(sample=SMOTE(random_state=42))),('E09 Oversampling',dict(sample=RandomOverSampler(random_state=42))),('E09 Undersampling',dict(sample=RandomUnderSampler(random_state=42))),('E09 Class weight',dict(model=LogisticRegression(max_iter=2000,class_weight='balanced'))),('E10 KNN',dict(model=KNeighborsClassifier())),('E10 SVM',dict(model=SVC(probability=True,random_state=42))),('E10 Tree',dict(model=DecisionTreeClassifier(random_state=42),scale='none')),('E10 Forest',dict(model=RandomForestClassifier(n_estimators=100,random_state=42),scale='none')),('E13 L1',dict(model=LogisticRegression(penalty='l1',solver='liblinear',max_iter=2000)))]
    for lr in [.0001,.001,.01,.1]: configs.append((f'E11 SGD {lr}',dict(model=SGDClassifier(loss='log_loss',learning_rate='constant',eta0=lr,max_iter=1000,tol=None,random_state=42))))
    rows=[]; folds=[]
    for name,kw in configs:
        s=cross_validate(build(**kw),X,y,cv=cv,scoring=scoring,n_jobs=1,error_score='raise')
        row={'experiment':name,**{k:s['test_'+k].mean() for k in scoring},'f1_std':s['test_f1'].std(),'fit_seconds':s['fit_time'].mean()}; row['log_loss']=-row.pop('neg_log_loss'); rows.append(row)
        for i in range(5): folds.append({'experiment':name,'fold':i+1,**{k:s['test_'+k][i] for k in scoring}})
    result=pd.DataFrame(rows); result['delta_f1_pp']=(result.f1-result.loc[result.experiment=='E01 Baseline LR','f1'].iloc[0])*100
    return result,pd.DataFrame(folds)

if __name__=='__main__':
    import sys
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('data/train.csv'); out=Path(sys.argv[2]) if len(sys.argv)>2 else Path('outputs/academic'); out.mkdir(parents=True,exist_ok=True)
    a,b=run(pd.read_csv(path)); a.to_csv(out/'experiment_results.csv',index=False); b.to_csv(out/'fold_results.csv',index=False); print(a[['experiment','f1','accuracy','delta_f1_pp']].to_string(index=False))
