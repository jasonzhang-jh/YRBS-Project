"""Compare predictor availability in the existing development folds."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from analysis import OUT, SEED, pipeline, read_data

DEMOGRAPHICS = ['Q2', 'Q3', 'RACEETH']
DISTRESS = ['Q26', 'Q84']


def main():
    raw, _ = read_data()
    split = pd.read_csv(OUT / 'split.csv', index_col='row_id')
    folds = split.loc[split.partition.eq('development'), 'cv_fold']
    df = raw.loc[folds.index]
    y = df.Q27.eq('1')
    registry = pd.read_csv(OUT / 'feature_registry.csv')
    broad = registry.loc[registry.candidate, 'variable'].tolist()
    assert not set(broad).intersection(['Q27', 'Q28', 'Q29', 'Q30'])
    assert set(DISTRESS).issubset(broad)
    sets = {
        'Demographics': DEMOGRAPHICS,
        'Demographics + distress': DEMOGRAPHICS + DISTRESS,
        'Broad without direct distress': [q for q in broad if q not in DISTRESS],
        'Broad with direct distress': broad,
    }
    rows = []
    for name, columns in sets.items():
        for fold in sorted(folds.unique()):
            train = folds.ne(fold)
            model = pipeline(LogisticRegression(C=.1, max_iter=3000, random_state=SEED))
            model.fit(df.loc[train, columns], y.loc[train])
            scores = model.predict_proba(df.loc[~train, columns])[:, 1]
            rows.append({'inputs':name, 'fold':fold,
                         'ap':average_precision_score(y.loc[~train], scores),
                         'auroc':roc_auc_score(y.loc[~train], scores)})
    result = pd.DataFrame(rows)
    assert result.groupby('inputs').size().eq(5).all()
    result.to_csv(OUT / 'ideation_without_distress.csv', index=False)
    print(result.pivot(index='inputs', columns='fold', values='ap').round(3))
    print(result.groupby('inputs')[['ap','auroc']].mean().round(4))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
