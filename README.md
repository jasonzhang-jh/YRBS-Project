# Beyond Sadness: Suicidal Ideation in the 2023 YRBS

Jason, Sissi, Coco, and Jessica · DATASCI 347, Fall 2026

## Abstract

We used the 2023 national Youth Risk Behavior Survey (YRBS) to study how well survey responses distinguish students who reported past-year suicidal ideation. XGBoost achieved a held-out average precision of 0.656 and an AUROC of 0.874. Among students reporting ideation, an eight-item clustering analysis identified two profiles that differed most clearly in reported bullying. A broader, exploratory latent class analysis found additional patterns across substance use, housing, school experiences, and sleep.

## Introduction

We asked two questions.

1. How well do demographic, psychosocial, and behavioral survey responses distinguish students who reported seriously considering suicide in the past year?
2. Among students who reported ideation, what combinations of experiences occur together, and how do reported plans and attempts vary across the resulting profiles?

The [CDC's national YRBS summary](https://www.cdc.gov/yrbs/data/index.html) provides population context. We used held-out prediction to compare models, then examined patterns across students' responses to several questions at once. The prediction analysis applies regularized logistic regression, PCA, random forests, and boosting from the course. The profiling analysis extends that work through multiple correspondence analysis (MCA), resampling, and categorical latent class analysis (LCA).

## Repository structure

| Location | Contents |
|---|---|
| [data/](data/) | CDC download instructions and expected filenames |
| [scripts/](scripts/) | Python analysis and figure-generation scripts |
| [results/data/](results/data/) | Data audit, feature registry, and saved development/test split |
| [results/prediction/](results/prediction/) | Model comparisons, predictor checks, and evaluation plots |
| [results/profiles/](results/profiles/) | MCA and k-means results, outcomes, and sensitivity analyses |
| [results/latent-classes/](results/latent-classes/) | LCA model comparisons, item profiles, and held-out outcomes |
| [docs/core-results.md](docs/core-results.md) | Detailed report on prediction and the eight-item profiling analysis |

## Setup

The public 2023 national YRBS file has 20,103 students. Of the 19,667 who answered the ideation item (Q27), 4,214 reported ideation. The weighted prevalence was 20.4%. We used 15,544 students for development and 4,123 for testing. We split and cross-validated by released STRATUM–PSU combinations. See the [data audit](results/data/data_audit.json) and [frozen split](results/data/split.csv).

- **Prediction.** We compared a small reference logistic model, ridge logistic regression, L1/elastic-net logistic regression, PCA plus logistic regression, random forest, and XGBoost. Within each training fold, we retained questions with at most 20% missing responses, imputed modes, added missingness indicators, and one-hot encoded categorical responses. The broad pool excluded the ideation, plan, attempt, and medically treated attempt items. We selected models by average precision in five-fold grouped cross-validation.
- **Core profiling.** We used eight questions about sadness, bullying, school avoidance, sleep, activity, and substance use. Among students reporting ideation, 2,591 development students answered all eight. We fit MCA and k-means in development, then applied the frozen transformation and group centers to 735 complete-case test students reporting ideation. We compared plans and attempts using the available responses to each outcome.
- **Exploratory LCA.** We fit one through five classes using 92 categorical items from 3,397 development students reporting ideation. The panel excludes the respondent's suicide-related items, continuous height and weight, and eight items about sexual behavior or experiences that follow the lifetime intercourse question or refer to a past sexual encounter. The model uses observed answers when items are missing. We estimated the model on development data and used the same response probabilities to assign held-out students to their most probable class for a descriptive comparison.

### Reproduce the analysis

Use Python 3.12. The dependency versions are in [requirements.txt](requirements.txt). On macOS, install an OpenMP runtime if needed for XGBoost, for example with `brew install libomp` if you use Homebrew. The commands below use a POSIX shell and run from the repository root. Download the three CDC files using the [data instructions](data/README.md).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import sys; sys.path.insert(0, 'scripts'); import analysis; import xgboost; print(xgboost.__version__)"

export YRBS_RESULTS_DIR=runs/reproduction
mkdir -p "$YRBS_RESULTS_DIR"
cp results/data/split.csv "$YRBS_RESULTS_DIR/split.csv"
python scripts/analysis.py audit
python scripts/analysis.py predict
python scripts/analysis.py profile
python scripts/analysis.py evaluate
python scripts/summarize.py
```

The [CDC data page](https://www.cdc.gov/yrbs/data/index.html) lists the 2023 national files. The audit records SHA-256 hashes for comparison with the [submitted audit](results/data/data_audit.json). For a separate copy of the data, set `YRBS_DATA_DIR` to the folder containing the three files. The analysis writes newly generated files under `runs/reproduction/` by default. Choose a new output directory for each fresh run because the evaluation stage writes a marker that protects the frozen test results.

After the core run, use these commands for the supplementary analyses. Model sweeps can take several minutes or longer.

```sh
python scripts/ideation_predictor_blocks.py
python scripts/ideation_without_distress.py
python scripts/clustering_sensitivity.py
python scripts/broad_method_sweep.py
python scripts/export_lca_profiles.py
python scripts/lca_heldout_outcomes.py
```

The broad sweep creates the LCA model comparison. The export script creates the full item-by-class table and its searchable HTML view. The last script produces the held-out plans and attempts table. The published figures and aggregate results are already in [results/](results/).

## Results

### RQ1. Held-out prediction of reported ideation

| Model | Average precision | AUROC | Brier score |
|---|---:|---:|---:|
| Constant benchmark | 0.198 | 0.500 | 0.159 |
| Small reference logistic regression | 0.464 | 0.814 | 0.122 |
| Ridge logistic regression | 0.637 | 0.870 | 0.107 |
| L1 logistic regression, selected in elastic-net grid | 0.640 | 0.872 | 0.106 |
| PCA + logistic regression | 0.613 | 0.852 | 0.112 |
| Random forest | 0.654 | 0.874 | 0.107 |
| XGBoost | 0.656 | 0.874 | 0.105 |

The broader predictors improved performance over the small demographics-and-sadness model. XGBoost and random forest performed similarly. On the development folds, adding bullying and sleep to the demographics-and-sadness model raised average precision from 0.470 to 0.569. These block comparisons estimate predictive performance for sets of questions. [Held-out metrics](results/prediction/test_model_comparison.csv) · [Predictor blocks](results/prediction/ideation_predictor_blocks.csv)

![Held-out precision–recall and calibration curves](results/prediction/test_prediction_curves.png)

### RQ2. Exploratory profiles among students reporting ideation

School bullying was reported by about 83% of development students in the higher-victimization profile and 16% in the other profile. Persistent sadness was common in both. The higher-victimization profile also had higher reported rates of plans and attempts in the held-out sample. Counts below use students who answered the relevant outcome item.

| Past-year outcome | Other profile | Higher-victimization profile |
|---|---:|---:|
| Plans, unweighted | 267/469 (56.9%) | 187/264 (70.8%) |
| Plans, survey-weighted | 50.6% | 62.1% |
| Attempts, unweighted | 143/456 (31.4%) | 143/256 (55.9%) |
| Attempts, survey-weighted | 27.6% | 45.0% |

[Original response distributions](results/profiles/profile_development_responses.csv) · [Held-out profile outcomes](results/profiles/profile_test_outcomes.csv)

![Eight-item profile response summaries](results/profiles/profile_summary.png)

The 92-item LCA found variation in substance-use patterns across several classes. The smallest development class (133 students) stood out for housing instability, school bullying, and short sleep. In the held-out sample, 27 of the 35 students in that class who answered the attempt question reported an attempt. Estimates for that class are especially sensitive to its small denominator. Each item percentage describes how common a response was in the class, and students in a class can report different combinations of experiences. [All 92 item profiles](results/latent-classes/92_item_all_class_responses.csv) · [Held-out LCA outcomes](results/latent-classes/92_item_lca_heldout_outcomes.csv)

### Supplementary results and model choices

- **Prediction.** We selected XGBoost using development-fold average precision. The tuning grids, including PCA dimensions, are specified in [analysis.py](scripts/analysis.py). See the [development comparison](results/prediction/development_model_comparison.csv), [chosen settings](results/prediction/prediction_freeze.json), and [distress-item sensitivity analysis](results/prediction/ideation_without_distress.csv).
- **MCA and k-means.** We compared 2, 4, and 6 MCA dimensions and 2–5 groups. Among candidates with every group comprising at least 5% of development students, four MCA dimensions and two groups had the highest mean resampling agreement (adjusted Rand index 0.929). The silhouette was 0.300. When we combined the two bullying questions, substance use became more prominent, showing how closely the profiles depend on the selected survey items. [Candidate settings](results/profiles/profile_candidates.csv) · [Sensitivity comparisons](results/profiles/clustering_sensitivity/method_comparison.csv)
- **LCA.** The five-class solution had the lowest Bayesian information criterion (BIC) among the one- through five-class models tested for the 92-item panel. Five was the upper limit of the search. [BIC table](results/latent-classes/lca_comparison.csv) · [Item coverage](results/latent-classes/inputs.csv)

![Selected response rates across the five exploratory latent classes](results/latent-classes/five_lca_profiles.png)

## Discussion

The predictive results show how much information the survey responses carry about ideation reported in the same survey. The profiles show how multiple experiences vary together among students who reported ideation. The change after combining the two bullying items suggests that survey design can influence the pattern the algorithm identifies.

Self-report, missing responses, the complete-case requirement for the core clustering analysis, and reliance on one survey year limit interpretation. The cross-sectional data establish neither the sequence of events nor how well these models would predict future attempts. The weighted rates are descriptive and lack survey-design confidence intervals. The profiles need independent replication before they could inform any clinical classification.

## Conclusion

Broader survey information improved the classification of reported ideation relative to the small reference model. The eight-item analysis highlighted a victimization pattern, and the 92-item analysis showed additional combinations of experiences. The observed differences in reported plans and attempts give concrete comparisons for future studies to examine in independent data.

## References

- [CDC Youth Risk Behavior Survey data and documentation](https://www.cdc.gov/yrbs/data/index.html)
- [CDC 2023 national YRBS data user's guide and codebook](https://www.cdc.gov/yrbs/media/pdf/2023/2023_National_YRBS_Data_Users_Guide508.pdf)
- [Lanza et al., *PROC LCA: A SAS Procedure for Latent Class Analysis*](https://pmc.ncbi.nlm.nih.gov/articles/PMC2785099/)
