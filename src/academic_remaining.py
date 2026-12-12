"""Remaining controlled experiments. Final test only with explicit --final flag."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score, balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import cross_validate, cross_val_predict, train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as IP
from imblearn.over_sampling import SMOTENC
from scipy.special import expit
from scipy.stats import binomtest
try:
    from .academic_experiments import build
except ImportError:
    from academic_experiments import build

class DropFeature(BaseEstimator, TransformerMixin):
    def __init__(self, name): self.name=name
    def fit(self,X,y=None): return self
    def transform(self,X): return X.drop(columns=[self.name])

class GDClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self,batch_size=32,lr=.01,epochs=100):
        self.batch_size=batch_size; self.lr=lr; self.epochs=epochs
    def fit(self,X,y):
        X=np.asarray(X); y=np.asarray(y); self.classes_=np.array([0,1]); self.w_=np.zeros(X.shape[1]); self.b_=0.; rng=np.random.default_rng(42); self.loss_=[]; self.updates_=0
        for _ in range(self.epochs):
            idx=rng.permutation(len(y))
            for start in range(0,len(y),self.batch_size):
                ids=idx[start:start+self.batch_size]; a=X[ids]; e=expit(a@self.w_+self.b_)-y[ids]; self.w_-=self.lr*(a.T@e/len(ids)); self.b_-=self.lr*e.mean(); self.updates_+=1
            z=X@self.w_+self.b_; self.loss_.append(float(np.mean(np.logaddexp(0,z)-y*z)))
        return self
    def predict_proba(self,X):
        p=expit(np.asarray(X)@self.w_+self.b_); return np.column_stack([1-p,p])
    def predict(self,X): return (self.predict_proba(X)[:,1]>=.5).astype(int)

def smotenc_pipeline():
    nums=['Age','Fare','SibSp','Parch']; cats=['Sex','Embarked','Pclass']
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),('cat',SimpleImputer(strategy='most_frequent'),cats)],verbose_feature_names_out=False).set_output(transform='pandas')
    enc=ColumnTransformer([('num','passthrough',nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])
    return IP([('pre',pre),('sample',SMOTENC(categorical_features=cats,random_state=42)),('encode',enc),('model',LogisticRegression(max_iter=2000))])

def run(df,out,final=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    X,T,y,t=train_test_split(df.drop(columns='Survived'),df.Survived,test_size=.2,stratify=df.Survived,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    configs={'Baseline LR':build(),'All features LR':build(features=True),'SMOTENC':smotenc_pipeline(),'L1 corrected':build(model=LogisticRegression(solver='liblinear',l1_ratio=1,C=1,max_iter=2000))}
    for name in ['FamilySize','IsAlone','Title','HasCabin']:
        p=build(features=True); pre=p.named_steps['pre']; pre.transformers=[(n,tr,[c for c in cols if c!=name]) for n,tr,cols in pre.transformers]; configs['Without '+name]=p
    for name,b in [('Batch GD',100000),('SGD',1),('Mini-Batch GD',32)]: configs[name]=build(model=GDClassifier(batch_size=b))
    configs.update({'Tuned LR':build(model=LogisticRegression(C=.1,max_iter=2000),features=True),'Tuned Forest':build(model=RandomForestClassifier(n_estimators=100,max_depth=10,min_samples_leaf=1,random_state=42),features=True,scale='none'),'Forest + MinMax':build(model=RandomForestClassifier(n_estimators=100,max_depth=10,random_state=42),features=True,scale='minmax'),'LR + MinMax':build(model=LogisticRegression(C=.1,max_iter=2000),features=True,scale='minmax'),'LR + balanced':build(model=LogisticRegression(C=.1,max_iter=2000,class_weight='balanced'),features=True)})
    rows=[]; foldrows=[]; gd=[]
    for name,p in configs.items():
        s=cross_validate(p,X,y,cv=cv,scoring=['f1','accuracy','precision','recall','roc_auc'],return_estimator=True,error_score='raise')
        rows.append({'experiment':name,**{k:s['test_'+k].mean() for k in ['f1','accuracy','precision','recall','roc_auc']},'f1_std':s['test_f1'].std(),'fit_seconds':s['fit_time'].mean()})
        for i,v in enumerate(s['test_f1']): foldrows.append({'experiment':name,'fold':i+1,'f1':v})
        if name in ['Batch GD','SGD','Mini-Batch GD']:
            for i,e in enumerate(s['estimator']):
                m=e.named_steps['model']; gd.extend({'method':name,'fold':i+1,'epoch':j+1,'loss':v,'updates_total':m.updates_} for j,v in enumerate(m.loss_))
    r=pd.DataFrame(rows); r.to_csv(out/'remaining_results.csv',index=False); pd.DataFrame(foldrows).to_csv(out/'remaining_folds.csv',index=False); pd.DataFrame(gd).to_csv(out/'gd_loss.csv',index=False)
    candidates=['Tuned LR','Tuned Forest','Forest + MinMax','LR + MinMax','LR + balanced']; winner=r[r.experiment.isin(candidates)].sort_values('f1',ascending=False).iloc[0].experiment
    print(r.to_string(index=False)); print('Selected:',winner)
    if final:
        # Selection frozen before holdout access. Baseline comparison is pre-specified.
        results=[]; preds={}
        for name in ['Baseline LR',winner]:
            p=configs[name].fit(X,y); pred=p.predict(T); prob=p.predict_proba(T)[:,1]; preds[name]=pred
            tn,fp,fn,tp=confusion_matrix(t,pred,labels=[0,1]).ravel()
            results.append(dict(model=name,accuracy=accuracy_score(t,pred),f1=f1_score(t,pred),precision=precision_score(t,pred),recall=recall_score(t,pred),roc_auc=roc_auc_score(t,prob),balanced_accuracy=balanced_accuracy_score(t,pred),log_loss=log_loss(t,prob),tn=tn,fp=fp,fn=fn,tp=tp))
        a=preds['Baseline LR']==t.to_numpy(); b=preds[winner]==t.to_numpy(); n01=int((~a&b).sum()); n10=int((a&~b).sum()); pval=binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.
        pd.DataFrame(results).to_csv(out/'final_test_results.csv',index=False); pd.DataFrame([dict(baseline_wrong_final_right=n01,baseline_right_final_wrong=n10,p_value=pval)]).to_csv(out/'mcnemar.csv',index=False); print(pd.DataFrame(results)); print('McNemar',n01,n10,pval)
    return r
if __name__=='__main__': run(pd.read_csv(sys.argv[1]),sys.argv[2], '--final' in sys.argv)
