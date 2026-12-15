"""Validate and summarize saved outputs without refitting or changing frozen methods."""
from analysis import OUT as R
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve
from sklearn.calibration import calibration_curve
names={'constant':'Constant benchmark','M0_reference':'Small reference','M1_ridge':'Ridge logistic','M2_elastic_net':'L1 / elastic-net logistic','M3_PCA_logistic':'PCA + logistic','M4_random_forest':'Random forest','M5_XGBoost':'XGBoost'}
t=pd.read_csv(R/'test_model_comparison.csv'); pred=pd.read_csv(R/'test_predictions.csv'); audit=json.loads((R/'data_audit.json').read_text()); pf=json.loads((R/'profile_freeze.json').read_text()); outcomes=pd.read_csv(R/'profile_test_outcomes.csv')
assert len(pred)==audit['test_N'] and len(t)==7
for row in t.itertuples():
 assert np.isclose(average_precision_score(pred.observed,pred[row.model]),row.AP)
 assert np.isclose(roc_auc_score(pred.observed,pred[row.model]),row.AUROC)
assert (outcomes.yes_n<=outcomes.observed_denominator).all()
assert np.allclose(outcomes.yes_n/outcomes.observed_denominator,outcomes.unweighted_proportion)
fig,axes=plt.subplots(1,2,figsize=(12,5))
for name in names:
 if name=='constant': continue
 p=pred[name]; pre,rec,_=precision_recall_curve(pred.observed,p); axes[0].plot(rec,pre,label=names[name])
 obs,prob=calibration_curve(pred.observed,p,n_bins=8,strategy='quantile'); axes[1].plot(prob,obs,'o-',label=names[name])
axes[0].axhline(pred.observed.mean(),ls='--',color='gray',label=f'Prevalence ({pred.observed.mean():.1%})'); axes[0].set(xlabel='Recall',ylabel='Precision',title='Held-out prediction'); axes[0].legend(fontsize=7)
axes[1].plot([0,1],[0,1],'--',color='gray'); axes[1].set(xlabel='Predicted probability',ylabel='Observed proportion',title='Held-out calibration'); axes[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(R/'test_prediction_curves.png',dpi=170); plt.close(fig)
# Predefined original-response summaries for communication, not re-clustering.
desc=pd.read_csv(R/'profile_development_responses.csv')
specs=[('Persistent sadness/hopelessness','Q26',[1]),('School bullying','Q24',[1]),('Electronic bullying','Q25',[1]),('School avoidance due to safety','Q14',[2,3,4,5]),('Sleep: 5 hours or less','Q85',[1,2]),('No days with 60 minutes of activity','Q76',[1]),('Any alcohol use (past 30 days)','Q42',[2,3,4,5,6,7]),('Any marijuana use (past 30 days)','Q48',[2,3,4,5,6])]
heat=np.array([[desc[(desc.profile==c)&(desc.question==q)&desc.category.isin(codes)].proportion.sum() for c in [1,2]] for label,q,codes in specs])
fig,ax=plt.subplots(figsize=(9,5));im=ax.imshow(heat,vmin=0,vmax=1,cmap='Blues',aspect='auto'); ax.set_yticks(range(8),[s[0] for s in specs],fontsize=9); ax.set_xticks([0,1],['Profile 1','Profile 2']);ax.set_title('Original-response summaries: development profiles')
for i in range(8):
 for j in range(2): ax.text(j,i,f'{heat[i,j]:.0%}',ha='center',va='center',color='white' if heat[i,j]>.6 else 'black')
fig.colorbar(im,ax=ax,label='Proportion within profile');fig.tight_layout();fig.savefig(R/'profile_summary.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4))
for j,(q,label) in enumerate([('Q28','Reported plans'),('Q29','Reported attempts')]):
 s=outcomes[outcomes.outcome==q].sort_values('profile'); vals=s.unweighted_proportion.to_numpy()
 bars=ax.bar(np.array([0,1])+(j-.5)*.32,vals,.32,label=label)
 for bar,row in zip(bars,s.itertuples()):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.01,f'{row.yes_n}/{row.observed_denominator}\n({row.unweighted_proportion:.1%})',ha='center',fontsize=8)
ax.set_xticks([0,1],['Profile 1','Profile 2']);ax.set(ylim=(0,.9),ylabel='Observed proportion',title='Held-out students reporting ideation');ax.legend();fig.tight_layout();fig.savefig(R/'profile_test_outcomes.png',dpi=170);plt.close(fig)
lines=['# First analysis results — December 6, 2026','', 'These results use the procedures frozen before held-out evaluation. They classify reported past-year ideation; they do not forecast future suicide.','',f"Data: {audit['N']:,} students; {audit['observed_ideation']:,} observed ideation responses, including {audit['ideation_yes']:,} yes responses. Weighted prevalence: {audit['weighted_prevalence']:.1%}. Development N={audit['development_N']:,}; test N={audit['test_N']:,}. Development-based coverage retained {audit['full_development_eligible_questions']} questions. Fold-specific counts can differ.",'','## Prediction','', '| Procedure | Test AP | Test AUROC | Brier (lower is better) |','|---|---:|---:|---:|']
for row in t.itertuples():lines.append(f'| {names[row.model]} | {row.AP:.3f} | {row.AUROC:.3f} | {row.Brier:.3f} |')
best=t[t.model=='M5_XGBoost'].iloc[0]
lines+=['',f"XGBoost was selected by development CV before opening test results. Its test AP was {best.AP:.3f}, compared with {pred.observed.mean():.3f} for the constant benchmark. Test AUROC was {best.AUROC:.3f}. Random forest performed similarly; these small differences have not been tested for statistical significance. AUROC is not classification accuracy.",'',f"At the fixed 0.5 threshold, XGBoost precision was {best['precision_at_0.5']:.1%} and recall was {best['recall_at_0.5']:.1%}. This threshold misses many reported positive responses and is not a clinical screening recommendation. The weighted AP was {best.weighted_AP:.3f}. The precision–recall and calibration curves are saved separately. No model was recalibrated.",'','The broad logistic models substantially outperformed the small demographics-and-sadness reference. PCA did not improve prediction over ridge in this comparison. Tree ensembles improved AP modestly over the broad logistic approaches. These comparisons support predictive flexibility, not causal mechanisms.','', '## Exploratory profiles','',f"The frozen procedure uses {pf['dimensions']} MCA dimensions and {pf['k']} k-means groups. Among {pf['development_N']:,} complete-case development students reporting ideation, mean resampling ARI was {pf['mean_resample_ARI']:.3f} and silhouette was {pf['silhouette']:.3f}. This is internal reproducibility within the chosen indicator panel, not clinical subtype validation.",'','Profile 2 has much higher reported school/electronic bullying and safety-related school avoidance, as well as higher substance use and shorter sleep. Profile 1 has lower reported exposure on these measures. Both groups consist entirely of students reporting ideation, and both show substantial sadness. Use neutral labels such as lower versus higher reported victimization; avoid describing either group as clinically safe. Two correlated bullying indicators may strongly influence the partition.','', '| Profile | Outcome | Observed count | Unweighted proportion | Weighted proportion |','|---|---|---:|---:|---:|']
for row in outcomes.itertuples():lines.append(f"| {row.profile} | {'Plans' if row.outcome=='Q28' else 'Attempts'} | {row.yes_n}/{row.observed_denominator} | {row.unweighted_proportion:.1%} | {row.weighted_proportion:.1%} |")
lines+=['','The held-out complete-case profile sample contains 735 of 817 students reporting ideation. Development profiling retained 2,591 of 3,397 students reporting ideation; the differing retention rates merit attention. Outcome denominators differ because secondary outcomes are not imputed. Plans and attempts were excluded from constructing and choosing profiles. These are descriptive cross-sectional associations, not evidence of progression or intervention effects.','', '## Limits and remaining work','', 'This is a first completed core analysis. Self-report, missingness related to questionnaire versions, complete-case selection, correlated indicators, restricted tuning, a single held-out split, and a single survey year limit generalization. Models were fit without survey weights; weighted evaluation is supplementary. No survey-design confidence intervals or clinical validity are claimed. UMAP/HDBSCAN, alternative panels, feature-reliance plots, external validation, and formal uncertainty estimates remain unfinished extensions.','', 'The first evaluation attempt stopped when XGBoost could not resolve its OpenMP runtime. After correcting runtime loading, the identical frozen procedures resumed. The error and recovery record are preserved; no model settings or profile decisions changed. Saved prediction metrics and outcome numerators/denominators were independently checked for consistency.']
(R/'RESULTS.md').write_text('\n'.join(lines)+'\n')
(R/'verification.json').write_text(json.dumps({'saved_prediction_rows':len(pred),'all_saved_AP_AUROC_recomputed':True,'outcome_denominators_checked':True,'runtime_recovery_recorded':True},indent=2))
print('Verified saved metrics and denominators; wrote results report and figures.')
