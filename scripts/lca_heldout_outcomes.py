"""Describe concurrent reported outcomes in the frozen five-class 92-item model."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from analysis import OUT, SEED, read_data
from broad_method_sweep import CONTINUOUS, DEST, EXCLUDED, FOLLOWUPS
from latent_class_profiles import encode, fit


def main():
    raw, _ = read_data()
    split = pd.read_csv(OUT / 'split.csv', index_col='row_id')
    items = [f'Q{i}' for i in range(1, 108)
             if f'Q{i}' not in EXCLUDED | CONTINUOUS | FOLLOWUPS] + ['RACEETH']
    assert len(items) == 92 and not set(items) & {'Q27', 'Q28', 'Q29', 'Q30'}
    dev = raw.loc[split.index[split.partition.eq('development')]].query("Q27 == '1'")
    test = raw.loc[split.index[split.partition.eq('test')]].query("Q27 == '1'")
    assert len(dev) == 3397 and len(test) == 817 and dev.index.intersection(test.index).empty
    x, edges = encode(dev[items])
    ll, posterior, shares, theta, converged = fit(x, edges, 5, SEED + 5, starts=8)
    prior = pd.read_csv(DEST / 'lca_comparison.csv').query('inputs == 92 and k == 5').iloc[0]
    bic = -2 * ll + (4 + 5 * sum(np.diff(edges) - 1)) * np.log(len(dev))
    assert converged and abs(bic - prior.BIC) < 1e-5
    counts = pd.Series(posterior.argmax(axis=1)).value_counts().sort_values(ascending=False)
    assert counts.tolist() == [1158, 952, 619, 535, 133]
    blocks = []
    unseen = 0
    for item in items:
        levels = pd.get_dummies(dev[item]).columns
        unseen += (test[item].notna() & ~test[item].isin(levels)).sum()
        blocks.append(pd.get_dummies(test[item], dtype=float).reindex(columns=levels, fill_value=0))
    test_x = np.hstack(blocks)
    assert test_x.shape[1] == x.shape[1] and test_x.any(axis=1).all()
    test_posterior = softmax(test_x @ np.log(theta.T) + np.log(shares), axis=1)
    assignment = test_posterior.argmax(axis=1)
    rows = []
    for display, group in enumerate(counts.index, 1):
        members = test.loc[assignment == group]
        for item, positive in [('Q28', {'1'}), ('Q29', set('2345'))]:
            observed = members.loc[members[item].notna()]
            yes = observed[item].isin(positive)
            all_observed = test[item].notna().to_numpy()
            soft_weights = test_posterior[all_observed, group]
            rows.append({
                'class': display, 'outcome': item, 'test_n': len(members),
                'observed_n': len(observed), 'yes': int(yes.sum()), 'proportion': yes.mean(),
                'survey_weighted': np.average(yes, weights=observed.WEIGHT),
                'posterior_weighted_unweighted_survey': np.average(
                    test.loc[all_observed, item].isin(positive), weights=soft_weights),
            })
    result = pd.DataFrame(rows)
    for item in ['Q28', 'Q29']:
        report = result[result.outcome == item]
        assert report.test_n.sum() == len(test)
        assert report.observed_n.sum() == test[item].notna().sum()
    result.to_csv(DEST / '92_item_lca_heldout_outcomes.csv', index=False)
    print('Unseen response values treated as unobserved:', unseen)
    print(result.round(4).to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
