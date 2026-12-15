# Core analysis results — December 6, 2026

For the final synthesis and exploratory follow-up, see the [repository README](../README.md).

These results use the procedures frozen before held-out evaluation. They classify reported past-year ideation; they do not forecast future suicide.

Data: 20,103 students; 19,667 observed ideation responses, including 4,214 yes responses. Weighted prevalence: 20.4%. Development N=15,544; test N=4,123. Development-based coverage retained 57 questions. Fold-specific counts can differ.

## Prediction

| Procedure | Test AP | Test AUROC | Brier (lower is better) |
|---|---:|---:|---:|
| Constant benchmark | 0.198 | 0.500 | 0.159 |
| Small reference | 0.464 | 0.814 | 0.122 |
| Ridge logistic | 0.637 | 0.870 | 0.107 |
| L1 / elastic-net logistic | 0.640 | 0.872 | 0.106 |
| PCA + logistic | 0.613 | 0.852 | 0.112 |
| Random forest | 0.654 | 0.874 | 0.107 |
| XGBoost | 0.656 | 0.874 | 0.105 |

XGBoost was selected by development CV before opening test results. Its test AP was 0.656, compared with 0.198 for the constant benchmark. Test AUROC was 0.874. Random forest performed similarly; these small differences have not been tested for statistical significance. AUROC is not classification accuracy.

At the fixed 0.5 threshold, XGBoost precision was 69.2% and recall was 46.4%. This threshold misses many reported positive responses and is not a clinical screening recommendation. The weighted AP was 0.616. The precision–recall and calibration curves are saved separately. No model was recalibrated.

The broad logistic models substantially outperformed the small demographics-and-sadness reference. PCA did not improve prediction over ridge in this comparison. Tree ensembles improved AP modestly over the broad logistic approaches. These comparisons support predictive flexibility, not causal mechanisms.

## Exploratory profiles

The frozen procedure uses 4 MCA dimensions and 2 k-means groups. Among 2,591 complete-case development students reporting ideation, mean resampling ARI was 0.929 and silhouette was 0.300. This is internal reproducibility within the chosen indicator panel, not clinical subtype validation.

Profile 2 has much higher reported school/electronic bullying and safety-related school avoidance, as well as higher substance use and shorter sleep. Profile 1 has lower reported exposure on these measures. Both groups consist entirely of students reporting ideation, and both show substantial sadness. Use neutral labels such as lower versus higher reported victimization; avoid describing either group as clinically safe. Two correlated bullying indicators may strongly influence the partition.

| Profile | Outcome | Observed count | Unweighted proportion | Weighted proportion |
|---|---|---:|---:|---:|
| 1 | Plans | 267/469 | 56.9% | 50.6% |
| 1 | Attempts | 143/456 | 31.4% | 27.6% |
| 2 | Plans | 187/264 | 70.8% | 62.1% |
| 2 | Attempts | 143/256 | 55.9% | 45.0% |

The held-out complete-case profile sample contains 735 of 817 students reporting ideation. Development profiling retained 2,591 of 3,397 students reporting ideation; the differing retention rates merit attention. Outcome denominators differ because secondary outcomes are not imputed. Plans and attempts were excluded from constructing and choosing profiles. These are descriptive cross-sectional associations, not evidence of progression or intervention effects.

## Limits and remaining work

This is a first completed core analysis. Self-report, missingness related to questionnaire versions, complete-case selection, correlated indicators, restricted tuning, a single held-out split, and a single survey year limit generalization. Models were fit without survey weights; weighted evaluation is supplementary. No survey-design confidence intervals or clinical validity are claimed. UMAP/HDBSCAN, alternative panels, feature-reliance plots, external validation, and formal uncertainty estimates remain unfinished extensions.

The first evaluation attempt stopped when XGBoost could not resolve its OpenMP runtime. After correcting runtime loading, the identical frozen procedures resumed. The error and recovery record are preserved; no model settings or profile decisions changed. Saved prediction metrics and outcome numerators/denominators were independently checked for consistency.
