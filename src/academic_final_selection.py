"""Second-stage model selection; holdout remains untouched by default."""
from academic_experiments import *
from sklearn.model_selection import RandomizedSearchCV
import joblib, sys

def run_selection(df,out):
    X,_,y,_=train_test_split(df.drop(columns='Survived'),df.Survived,test_size=.2,stratify=df.Survived,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    specs=[('LR',LogisticRegression(max_iter=2000),{'model__C':[.01,.1,1,10,100]},'standard'),('SVM',SVC(probability=True,random_state=42),{'model__C':[.1,1,10],'model__gamma':['scale',.01,.1]},'standard'),('KNN',KNeighborsClassifier(),{'model__n_neighbors':[3,5,7,11],'model__weights':['uniform','distance']},'standard'),('Tree',DecisionTreeClassifier(random_state=42),{'model__max_depth':[3,5,8,None],'model__min_samples_leaf':[1,3,5]},'none'),('Forest',RandomForestClassifier(random_state=42,n_estimators=100),{'model__max_depth':[3,5,10,None],'model__min_samples_leaf':[1,3,5]},'none')]
    rows=[]; best=None; bestscore=-1
    for name,model,grid,scale in specs:
        pipe=build(model=model,features=True,scale=scale)
        base=cross_validate(pipe,X,y,cv=cv,scoring='f1')['test_score'].mean()
        for method in ['Grid','Random']:
            search=(GridSearchCV(pipe,grid,cv=cv,scoring='f1') if method=='Grid' else RandomizedSearchCV(pipe,grid,cv=cv,scoring='f1',n_iter=min(5,len(list(__import__('sklearn').model_selection.ParameterGrid(grid)))),random_state=42))
            search.fit(X,y); rows.append(dict(model=name,method=method,before_f1=base,after_f1=search.best_score_,params=str(search.best_params_)))
            if search.best_score_>bestscore: bestscore=search.best_score_; best=search.best_estimator_; bestname=name
    probs=cross_val_predict(best,X,y,cv=cv,method='predict_proba')[:,1]
    thresholds=np.arange(.2,.801,.025); t=pd.DataFrame({'threshold':thresholds,'oof_f1':[f1_score(y,probs>=v) for v in thresholds]}); t.to_csv(out/'threshold_results.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'tuning_results.csv',index=False); print(pd.DataFrame(rows).to_string(index=False)); print(bestname,bestscore,t.loc[t.oof_f1.idxmax()].to_dict(),f1_score(y,probs>=.5))
    return best
if __name__=='__main__':
    out=Path(sys.argv[2]); run_selection(pd.read_csv(sys.argv[1]),out)
