"""E06 ek analiz: sabit, önceden seçilmiş parametrelerle FamilySize çıkarma. Holdout kullanılmaz."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
try:
    from .academic_experiments import build
except ImportError:
    from academic_experiments import build

def run(df,out):
    X,_,y,_=train_test_split(df.drop(columns='Survived'),df.Survived,test_size=.2,stratify=df.Survived,random_state=42)
    specs=[('LR',LogisticRegression(C=.1,max_iter=2000),'standard'),('SVM',SVC(C=10,gamma=.01,probability=True,random_state=42),'standard'),('KNN',KNeighborsClassifier(n_neighbors=11,weights='distance'),'standard'),('Tree',DecisionTreeClassifier(max_depth=3,min_samples_leaf=1,random_state=42),'none'),('Forest',RandomForestClassifier(n_estimators=100,max_depth=10,min_samples_leaf=1,random_state=42),'none')]
    rows=[]; folds=[]
    for name,model,scale in specs:
        for keep in [True,False]:
            p=build(model=model,features=True,scale=scale)
            if not keep:
                pre=p.named_steps['pre']; pre.transformers=[(n,tr,[c for c in cols if c!='FamilySize']) for n,tr,cols in pre.transformers]
            s=cross_validate(p,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring=['f1','accuracy'],error_score='raise')
            rows.append(dict(model=name,family_size=keep,f1=s['test_f1'].mean(),accuracy=s['test_accuracy'].mean()))
            folds.extend(dict(model=name,family_size=keep,fold=i+1,f1=v) for i,v in enumerate(s['test_f1']))
    r=pd.DataFrame(rows); out=Path(out); out.mkdir(parents=True,exist_ok=True); r.to_csv(out/'family_ablation.csv',index=False); pd.DataFrame(folds).to_csv(out/'family_ablation_folds.csv',index=False); return r
if __name__=='__main__':
    import sys
    print(run(pd.read_csv(sys.argv[1]),sys.argv[2]).to_string(index=False))
