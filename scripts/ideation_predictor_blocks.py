"""Compare prespecified predictor blocks with one logistic model and shared CV folds."""
from itertools import combinations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from analysis import OUT, SEED, pipeline, read_data

BASE = ['Q2', 'Q3', 'RACEETH']
BLOCKS = {'Sadness': ['Q26'], 'Bullying': ['Q24', 'Q25'], 'Sleep': ['Q85']}


def main():
    raw, _ = read_data()
    split = pd.read_csv(OUT / 'split.csv', index_col='row_id')
    folds = split.loc[split.partition.eq('development'), 'cv_fold']
    data = raw.loc[folds.index]
    y = data.Q27.eq('1').astype(int)
    rows = []
    for size in range(len(BLOCKS) + 1):
        for blocks in combinations(BLOCKS, size):
            cols = BASE + [item for block in blocks for item in BLOCKS[block]]
            for fold in sorted(folds.unique()):
                train = folds.ne(fold)
                model = pipeline(LogisticRegression(C=1, max_iter=3000, random_state=SEED))
                model.fit(data.loc[train, cols], y.loc[train])
                assert set(model.named_steps['coverage'].columns_) == set(cols)
                prob = model.predict_proba(data.loc[~train, cols])[:, 1]
                observed = y.loc[~train]
                rows.append({'block_set': ' + '.join(blocks) or 'Demographics only',
                             'fold': fold, 'ap': average_precision_score(observed, prob),
                             'auroc': roc_auc_score(observed, prob),
                             'brier': brier_score_loss(observed, prob)})
    frame = pd.DataFrame(rows)
    assert frame.groupby('block_set').size().eq(5).all()
    frame.to_csv(OUT / 'ideation_predictor_blocks_folds.csv', index=False)
    summary = frame.groupby('block_set', sort=False)[['ap', 'auroc', 'brier']].mean()
    summary.to_csv(OUT / 'ideation_predictor_blocks.csv')
    print(summary.round(4).to_string())


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
