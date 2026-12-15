"""YRBS 2023: development analyses. Use the evaluate stage to score the frozen procedures on the test set.
Run from any directory with the project virtual environment's Python.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse, json, re, hashlib, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
 precision_score, recall_score, confusion_matrix, precision_recall_curve,
 adjusted_rand_score, silhouette_score)
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import joblib
# Resolve the locally installed macOS OpenMP runtime for both fitting and loading.
import ctypes
_omp=Path("/opt/anaconda3/lib/libomp.dylib")
if _omp.exists(): ctypes.CDLL(str(_omp),mode=ctypes.RTLD_GLOBAL)
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('YRBS_RESULTS_DIR', ROOT / 'runs' / 'reproduction')).resolve()
RAW = Path(os.environ.get('YRBS_DATA_DIR', ROOT / 'data' / 'raw')).resolve()
OUT.mkdir(parents=True, exist_ok=True)
SEED=347
REFERENCE=['Q2','Q3','RACEETH','Q26']
# Fixed before inspecting any associations or secondary outcomes; one item per construct.
PANEL=['Q26','Q24','Q25','Q14','Q85','Q76','Q42','Q48']

def savejson(name,obj):
 (OUT/name).write_text(json.dumps(obj,indent=2,default=lambda o:o.item() if isinstance(o,np.generic) else str(o)))

def read_data():
 sas=(RAW/'input.sas').read_text()
 specs=re.findall(r'@(\d+)\s+(\w+)\s+\$?(\d+)\.(\d*)',sas.split(';\n\n/')[0] if False else sas)
 names=[x[1].upper() for x in specs]
 assert len(names)==len(set(names))
 df=pd.read_fwf(RAW/'XXH2023_YRBS_Data.dat',colspecs=[(int(s)-1,int(s)-1+int(w)) for s,n,w,d in specs],names=names,dtype=str,keep_default_na=False)
 df=df.apply(lambda x:x.str.strip().replace({'':np.nan,'.':np.nan}))
 for s,n,w,d in specs:
  if n.upper() in ['WEIGHT','STRATUM','PSU']:
   # SAS w.d uses implied decimals only when a decimal point is absent.
   v=df[n.upper()]; df[n.upper()]=pd.to_numeric(v)/np.where(v.str.contains('.',regex=False,na=False),1,10**int(d or 0))
 df.index.name='row_id'
 assert len(df)==20103, f'Unexpected row count: {len(df)}'
 assert set(df.Q27.dropna())=={'1','2'}
 assert df.Q27.eq('1').sum()==4214
 assert df.Q27.notna().sum()==19667
 assert set(df.Q29.dropna()) <= set('12345')
 assert df[['WEIGHT','STRATUM','PSU']].notna().all().all()
 assert (df.WEIGHT>0).all()
 labels=dict(re.findall(r'\b(Q\d+|raceeth)="([^"]*)"',sas,re.I))
 return df,{k.upper():v for k,v in labels.items()}

class Coverage(BaseEstimator,TransformerMixin):
 def __init__(self,threshold=.2): self.threshold=threshold
 def fit(self,X,y=None):
  self.columns_=list(X.columns[X.isna().mean()<=self.threshold]); return self
 def transform(self,X): return X[self.columns_]

def pipeline(model,scale=True,pca=False):
 steps=[('coverage',Coverage()),('impute',SimpleImputer(strategy='most_frequent',add_indicator=True)),
 ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]
 if scale: steps.append(('scale',StandardScaler()))
 if pca: steps.append(('pca',PCA(random_state=SEED,svd_solver='randomized')))
 return Pipeline(steps+[('model',model)])

def setup():
 df,labels=read_data(); eligible=df[df.Q27.notna()].copy()
 y=eligible.Q27.eq('1').astype(int)
 groups=eligible.STRATUM.astype(str)+'_'+eligible.PSU.astype(str)
 splitfile=OUT/'split.csv'
 if splitfile.exists():
  split=pd.read_csv(splitfile,index_col='row_id'); assert split.index.equals(eligible.index)
 else:
  tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(eligible,y,groups))
  split=pd.DataFrame({'partition':'development','cv_fold':-1},index=eligible.index)
  split.loc[eligible.index[te],'partition']='test'
  for f,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=SEED+1).split(eligible.iloc[tr],y.iloc[tr],groups.iloc[tr])):
   split.loc[eligible.iloc[tr].index[b],'cv_fold']=f
  split.to_csv(splitfile)
 dev=eligible.loc[split.partition.eq('development')]; test=eligible.loc[split.partition.eq('test')]
 assert not set(groups.loc[dev.index]) & set(groups.loc[test.index])
 for f in range(5):
  assert not set(groups.loc[dev.index[split.loc[dev.index,'cv_fold']!=f]]) & set(groups.loc[dev.index[split.loc[dev.index,'cv_fold']==f]])
 banned={4,5,6,7,27,28,29,30}
 candidates=[f'Q{i}' for i in range(1,108) if i not in banned]+['RACEETH']
 assert not set(candidates)&{'Q27','Q28','Q29','Q30','WEIGHT','PSU','STRATUM'}
 rows=[]
 for col in [f'Q{i}' for i in range(1,108)]+['RACEETH']:
  reason='candidate; fold-specific coverage filter'
  if col in ['Q27','Q28','Q29','Q30']: reason='excluded: target or reserved suicide outcomes'
  elif col in ['Q4','Q5']: reason='excluded: replaced with derived RACEETH'
  elif col in ['Q6','Q7']: reason='excluded: continuous anthropometrics outside first categorical pipeline'
  rows.append({'variable':col,'label':labels.get(col,'Derived race/ethnicity'),'development_missing_fraction':dev[col].isna().mean(),
  'candidate':col in candidates,'eligible_on_full_development':col in candidates and dev[col].isna().mean()<=.2,'role':reason})
 pd.DataFrame(rows).to_csv(OUT/'feature_registry.csv',index=False)
 savejson('data_audit.json',{'N':len(df),'observed_ideation':len(eligible),'ideation_yes':int(y.sum()),
 'raw_prevalence':float(y.mean()),'weighted_prevalence':float(np.average(y,weights=eligible.WEIGHT)),
 'missing_ideation':int(df.Q27.isna().sum()),'development_N':len(dev),'test_N':len(test),
 'development_ideation_N':int(dev.Q27.eq('1').sum()),'development_groups':groups.loc[dev.index].nunique(),
 'test_groups':groups.loc[test.index].nunique(),'candidate_questions':len(candidates),
 'full_development_eligible_questions':sum(dev[candidates].isna().mean()<=.2),
 'profile_panel':PANEL,'profile_development_complete_N':len(dev[dev.Q27.eq('1')].dropna(subset=PANEL)),
 'split_seed':SEED,'grouping':'STRATUM + PSU; not verified school IDs',
 'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.iterdir() if p.is_file()}})
 return dev,test,candidates,split,labels,groups

def prediction(dev,candidates,split):
 y=dev.Q27.eq('1').astype(int); fold=split.loc[dev.index,'cv_fold'].to_numpy()
 cv=[(np.where(fold!=f)[0],np.where(fold==f)[0]) for f in range(5)]
 lr=lambda **kw:LogisticRegression(max_iter=3000,random_state=SEED,**kw)
 models={
 'M0_reference':(REFERENCE,pipeline(lr()),{'model__C':[.1,1,10]}),
 'M1_ridge':(candidates,pipeline(lr()),{'model__C':[.1,1,10]}),
 'M2_elastic_net':(candidates,pipeline(lr(solver='saga',l1_ratio=.5,tol=.001)),{'model__C':[.1,1], 'model__l1_ratio':[.5,1.]}),
 'M3_PCA_logistic':(candidates,pipeline(lr(),pca=True),{'pca__n_components':[10,20,40], 'model__C':[1.]}),
 'M4_random_forest':(candidates,pipeline(RandomForestClassifier(n_estimators=200,random_state=SEED,n_jobs=2),scale=False),{'model__max_depth':[8,None], 'model__min_samples_leaf':[10,30]})}
 try:
  # Reuse an existing OpenMP runtime when macOS cannot resolve XGBoost rpaths.
  import ctypes
  omp=Path("/opt/anaconda3/lib/libomp.dylib")
  if omp.exists(): ctypes.CDLL(str(omp),mode=ctypes.RTLD_GLOBAL)
  from xgboost import XGBClassifier
  models['M5_XGBoost']=(candidates,pipeline(XGBClassifier(n_estimators=200,learning_rate=.05,random_state=SEED,n_jobs=2,eval_metric='logloss'),scale=False),{'model__max_depth':[2,4]})
 except Exception as exc:
  (OUT/'xgboost_unavailable.txt').write_text(str(exc)); print('XGBoost unavailable; other models continue.',flush=True)
 summary=[]
 for name,(cols,pipe,grid) in models.items():
  print('Fitting',name,flush=True)
  search=GridSearchCV(pipe,grid,scoring={'AP':'average_precision','AUROC':'roc_auc'},refit='AP',cv=cv,n_jobs=1,error_score='raise')
  search.fit(dev[cols],y)
  pd.DataFrame(search.cv_results_).to_csv(OUT/f'{name}_cv.csv',index=False)
  joblib.dump({'pipeline':search.best_estimator_,'columns':cols},OUT/f'{name}.joblib')
  summary.append({'model':name,'mean_CV_AP':search.best_score_, 'mean_CV_AUROC':search.cv_results_['mean_test_AUROC'][search.best_index_], 'parameters':json.dumps(search.best_params_)})
  pd.DataFrame(summary).to_csv(OUT/'development_model_comparison.csv',index=False)
  print(summary[-1],flush=True)
 best=max(summary,key=lambda x:x['mean_CV_AP'])['model']; obj=joblib.load(OUT/f'{best}.joblib')
 oof=cross_val_predict(obj['pipeline'],dev[obj['columns']],y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
 pd.DataFrame({'row_id':dev.index,'observed':y,'oof_probability':oof}).to_csv(OUT/'development_oof_predictions.csv',index=False)
 # A transparent fixed operating point; no threshold search on test data.
 savejson('prediction_freeze.json',{'preferred_model':best,'selection_metric':'mean development five-fold AP','threshold':.5,
 'recalibration':'none; calibration assessed diagnostically', 'models':[x['model'] for x in summary],
 'note':'CV estimates participate in tuning and are optimistic; held-out scores assess generalization.'})

class MCA:
 """Indicator-matrix MCA; respondent coordinates (G-p)/sqrt(J*p) projected by SVD.
 p is training category prevalence. New categories get all-zero coding and are counted.
 """
 def fit(self,X):
  self.encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
  g=self.encoder.fit_transform(X); self.p=g.mean(axis=0); self.J=X.shape[1]
  z=(g-self.p)/np.sqrt(self.J*self.p)
  _,s,vt=np.linalg.svd(z,full_matrices=False)
  self.axes=vt.T; self.eigenvalues=s*s/len(X); return self
 def transform(self,X):
  g=self.encoder.transform(X)
  return ((g-self.p)/np.sqrt(self.J*self.p))@self.axes

def profiling(dev,groups):
 x=dev[dev.Q27.eq('1')].dropna(subset=PANEL)[PANEL]
 assert len(x)>=300
 mca=MCA().fit(x); z=mca.transform(x)
 pd.DataFrame({'dimension':np.arange(1,len(mca.eigenvalues)+1),'inertia':mca.eigenvalues}).to_csv(OUT/'mca_inertia.csv',index=False)
 rng=np.random.default_rng(SEED); ug=groups.loc[x.index].unique(); configs=[]
 for d in [2,4,6]:
  for k in [2,3,4,5]:
   km=KMeans(n_clusters=k,n_init=20,random_state=SEED).fit(z[:,:d]); sizes=np.bincount(km.labels_)/len(x)
   sil=silhouette_score(z[:,:d],km.labels_,sample_size=min(1500,len(x)),random_state=SEED)
   ari=[]
   for b in range(20):
    # Group subsampling without replacement, refitting category handling and MCA each time.
    chosen=rng.choice(ug,size=max(2,int(.8*len(ug))),replace=False)
    take=groups.loc[x.index].isin(chosen).to_numpy()
    sub=MCA().fit(x.iloc[np.where(take)[0]])
    subkm=KMeans(n_clusters=k,n_init=10,random_state=SEED+b).fit(sub.transform(x.iloc[np.where(take)[0]])[:,:d])
    # Agreement on common training respondents; ARI does not require label matching.
    ari.append(adjusted_rand_score(km.labels_[take],subkm.labels_))
   configs.append({'dimensions':d,'k':k,'silhouette':sil,'smallest_fraction':min(sizes),'mean_resample_ARI':np.mean(ari),'min_resample_ARI':min(ari)})
   print('Profile',configs[-1],flush=True)
 pd.DataFrame(configs).to_csv(OUT/'profile_candidates.csv',index=False)
 valid=[c for c in configs if c['smallest_fraction']>=.05]
 selected=max(valid,key=lambda c:(c['mean_resample_ARI'],c['silhouette']))
 d=selected['dimensions']; k=selected['k']; km=KMeans(n_clusters=k,n_init=20,random_state=SEED).fit(z[:,:d])
 joblib.dump({'mca':mca,'kmeans':km,'dimensions':d,'panel':PANEL},OUT/'profiles.joblib')
 savejson('profile_freeze.json',dict(selected,selection='Highest mean stability among groups with >=5% development membership; no plan/attempt values accessed',
 panel=PANEL,development_N=len(x),resamples=20,resampling='80% of released design groups without replacement',
 reproducibility_flag=bool(selected['mean_resample_ARI']>=.6),flag_rule='Pragmatic exploratory mean ARI >=0.6; not a validated subtype criterion'))
 pd.DataFrame({'row_id':x.index,'profile':km.labels_+1}).to_csv(OUT/'profile_development_assignments.csv',index=False)
 # Display every original response category; avoid implying equal intervals on survey codes.
 desc=[]
 for j,col in enumerate(PANEL):
  for cat in sorted(x[col].unique()):
   for c in range(k):
    vals=x.loc[km.labels_==c,col]; desc.append({'profile':c+1,'question':col,'category':cat,'n':len(vals),'proportion':vals.eq(cat).mean()})
 pd.DataFrame(desc).to_csv(OUT/'profile_development_responses.csv',index=False)
 fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(z[:,0],z[:,1],c=km.labels_,s=5,alpha=.35,cmap='tab10'); ax.set(xlabel='MCA dimension 1',ylabel='MCA dimension 2',title='Development profiles (exploratory)'); fig.tight_layout(); fig.savefig(OUT/'profile_mca.png',dpi=160); plt.close(fig)
 heat=pd.DataFrame(desc).assign(response=lambda a:a.question+' = '+a.category).pivot(index='response',columns='profile',values='proportion')
 fig,ax=plt.subplots(figsize=(7,12)); im=ax.imshow(heat,aspect='auto',vmin=0,vmax=1,cmap='Blues'); ax.set_yticks(range(len(heat)),heat.index,fontsize=8); ax.set_xticks(range(k),[f'Profile {i+1}' for i in range(k)]); ax.set_title('Original response proportions within each profile'); fig.colorbar(im,ax=ax,label='Proportion'); fig.tight_layout(); fig.savefig(OUT/'profile_heatmap.png',dpi=160); plt.close(fig)

def evaluate(test, resume=False):
 marker=OUT/'test_evaluation_started.json'
 if marker.exists():
  old=json.loads(marker.read_text())
  if not resume or (OUT/'test_model_comparison.csv').exists():
   raise RuntimeError('Test evaluation already started/completed. Preserve the frozen analysis.')
  for filename,key in [('prediction_freeze.json','prediction_freeze_sha256'),('profile_freeze.json','profile_freeze_sha256')]:
   assert hashlib.sha256((OUT/filename).read_bytes()).hexdigest()==old[key], 'Frozen decisions changed.'
  savejson('evaluation_recovery.json',{'reason':'Resume identical frozen procedures after XGBoost OpenMP loading failure; no analytical choices changed.','original_marker':old})
 freeze=json.loads((OUT/'prediction_freeze.json').read_text()); pf=json.loads((OUT/'profile_freeze.json').read_text())
 savejson('test_evaluation_started.json',{'preferred_model':freeze['preferred_model'],'prediction_freeze_sha256':hashlib.sha256((OUT/'prediction_freeze.json').read_bytes()).hexdigest(),'profile_freeze_sha256':hashlib.sha256((OUT/'profile_freeze.json').read_bytes()).hexdigest()})
 y=test.Q27.eq('1').astype(int); rows=[]
 fig,axes=plt.subplots(1,2,figsize=(12,5))
 predictions=pd.DataFrame({'row_id':test.index,'observed':y})
 for name in ['constant']+freeze['models']:
  if name=='constant':
   dev,_,_,_,_,_=setup(); p=np.full(len(test),dev.Q27.eq('1').mean())
  else:
   obj=joblib.load(OUT/f'{name}.joblib'); p=obj['pipeline'].predict_proba(test[obj['columns']])[:,1]
  predictions[name]=p; pred=p>=freeze['threshold']
  row={'model':name,'AP':average_precision_score(y,p),'AUROC':roc_auc_score(y,p),'Brier':brier_score_loss(y,p),
  'precision_at_0.5':precision_score(y,pred,zero_division=0),'recall_at_0.5':recall_score(y,pred),
  'weighted_AP':average_precision_score(y,p,sample_weight=test.WEIGHT),'weighted_AUROC':roc_auc_score(y,p,sample_weight=test.WEIGHT),
  'weighted_Brier':brier_score_loss(y,p,sample_weight=test.WEIGHT),'confusion_TN_FP_FN_TP':confusion_matrix(y,pred).ravel().tolist()}
  rows.append(row)
  prec,rec,_=precision_recall_curve(y,p); axes[0].plot(rec,prec,label=name)
  if name!='constant':
   obs,prob=calibration_curve(y,p,n_bins=8,strategy='quantile'); axes[1].plot(prob,obs,'o-',label=name)
 pd.DataFrame(rows).to_csv(OUT/'test_model_comparison.csv',index=False); predictions.to_csv(OUT/'test_predictions.csv',index=False)
 axes[0].axhline(y.mean(),ls='--',color='gray'); axes[0].set(xlabel='Recall',ylabel='Precision',title='Held-out prediction'); axes[0].legend(fontsize=7)
 axes[1].plot([0,1],[0,1],'--',color='gray'); axes[1].set(xlabel='Predicted probability',ylabel='Observed proportion',title='Held-out calibration'); axes[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/'test_prediction_curves.png',dpi=160); plt.close(fig)
 obj=joblib.load(OUT/'profiles.joblib'); ideation=test[test.Q27.eq('1')]; x=ideation.dropna(subset=PANEL)
 z=obj['mca'].transform(x[PANEL]); assigned=obj['kmeans'].predict(z[:,:obj['dimensions']])+1
 pd.DataFrame({'row_id':x.index,'profile':assigned}).to_csv(OUT/'profile_test_assignments.csv',index=False)
 rows=[]
 for c in sorted(set(assigned)):
  sub=x.loc[assigned==c]
  for outcome in ['Q28','Q29']:
   obs=sub[sub[outcome].notna()]; yes=obs[outcome].eq('1') if outcome=='Q28' else obs[outcome].isin(['2','3','4','5'])
   rows.append({'profile':int(c),'outcome':outcome,'profile_N':len(sub),'observed_denominator':len(obs),'yes_n':int(yes.sum()),'unweighted_proportion':yes.mean(),'weighted_proportion':np.average(yes,weights=obs.WEIGHT) if len(obs) else np.nan,'exploratory_only':True,'stability_flag_passed':pf['reproducibility_flag']})
 pd.DataFrame(rows).to_csv(OUT/'profile_test_outcomes.csv',index=False)
 savejson('test_sample_summary.json',{'N':len(test),'ideation_prevalence':y.mean(),'profile_eligible_N':len(x),'ideation_N':len(ideation),'profile_retained_fraction':len(x)/len(ideation),'interpretation':'Cross-sectional descriptive comparisons. No clinical subtypes or causal/temporal progression established.'})
 print(pd.DataFrame(rows).to_string(index=False),flush=True)

def main():
 p=argparse.ArgumentParser(); p.add_argument('stage',choices=['audit','predict','profile','evaluate']); p.add_argument('--resume-incomplete',action='store_true'); a=p.parse_args()
 if a.stage in ['predict','profile'] and (OUT/'test_evaluation_started.json').exists():
  raise RuntimeError('Development is frozen after test evaluation; use a new experiment and evaluation sample.')
 with threadpool_limits(limits=2):
  dev,test,candidates,split,labels,groups=setup()
  if a.stage=='predict': prediction(dev,candidates,split)
  elif a.stage=='profile': profiling(dev,groups)
  elif a.stage=='evaluate': evaluate(test,resume=a.resume_incomplete)
  print('Completed',a.stage,flush=True)
if __name__=='__main__': main()
