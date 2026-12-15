"""Compare clustering methods on the original development profile sample."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from analysis import MCA, OUT, SEED, read_data, plt

DEST = OUT / 'clustering_sensitivity'
N_RESAMPLES = 20
ITEMS = {
    'Q26': ('Persistent sadness', '1'),
    'Q24': ('School bullying', '1'),
    'Q25': ('Electronic bullying', '1'),
    'Q14': ('Missed school due to safety', '2345'),
    'Q85': ('Sleep ≤5 hours', '12'),
    'Q76': ('No days with 60 min of activity', '1'),
    'Q42': ('Any alcohol use', '234567'),
    'Q48': ('Any marijuana use', '23456'),
}
ALL_ITEMS = list(ITEMS)


def binary_items(data):
    return pd.DataFrame(
        {item: data[item].isin(list(codes)).astype(float)
         for item, (_, codes) in ITEMS.items()}, index=data.index
    )


def representations(data, fitted_mca=None):
    raw = data[ALL_ITEMS]
    binary = binary_items(raw)
    combined = raw.drop(columns=['Q24', 'Q25']).assign(
        any_bullying=binary[['Q24', 'Q25']].max(axis=1).astype(str)
    )
    panels = {
        'No school bullying': raw.drop(columns='Q24'),
        'No electronic bullying': raw.drop(columns='Q25'),
        'One combined bullying item': combined,
        'No bullying items': raw.drop(columns=['Q24', 'Q25']),
    }
    mca = fitted_mca if fitted_mca is not None else MCA().fit(raw)
    values = {'Full MCA': mca.transform(raw)[:, :4]}
    values.update({name: MCA().fit(panel).transform(panel)[:, :4]
                   for name, panel in panels.items()})
    values['Direct binary responses'] = binary.to_numpy()
    return values


def fit_partitions(values, method, counts):
    if method == 'K-means':
        return {k: KMeans(n_clusters=k, n_init=20, random_state=SEED)
                .fit_predict(values) for k in counts}, None
    tree = linkage(values, method=method.lower(), metric='euclidean')
    cuts = cut_tree(tree, n_clusters=counts)
    return {k: cuts[:, col] for col, k in enumerate(counts)}, tree


def plot_profile_comparison(profiles):
    examples = [
        ('Full MCA', 'K-means', 'Original k-means'),
        ('Full MCA', 'Ward', 'Ward'),
        ('One combined bullying item', 'K-means', 'One bullying item'),
        ('No bullying items', 'K-means', 'No bullying items'),
    ]
    labels = ['School bullying', 'Electronic bullying', 'Missed school due to safety',
              'Persistent sadness', 'Sleep ≤5 hours', 'Any alcohol use', 'Any marijuana use']
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.9), layout='constrained', sharey=True)
    for ax, (representation, method, title) in zip(axes, examples):
        pair = profiles[(profiles.representation == representation)
                        & (profiles.method == method) & (profiles.k == 2)]
        values = pair[labels].to_numpy().T
        im = ax.imshow(values, vmin=0, vmax=1, cmap='Blues', aspect='auto')
        ax.set_title(title, fontsize=11)
        ax.set_xticks([0, 1], [f'Group {i}\n(n={n:,})' for i, n in zip(pair.group, pair.n)])
        ax.set_yticks(range(len(labels)), labels)
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f'{value:.0%}', ha='center', va='center',
                    color='white' if value > .58 else '#11233d')
    fig.colorbar(im, ax=axes, fraction=.025, pad=.02, label='Reported within group')
    fig.suptitle('Changing the bullying items changes what separates the groups', fontsize=15)
    fig.savefig(DEST / 'profile_comparison.png', dpi=180)
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    saved = joblib.load(OUT / 'profiles.joblib')
    assignments = pd.read_csv(OUT / 'profile_development_assignments.csv',
                              index_col='row_id')
    split = pd.read_csv(OUT / 'split.csv', index_col='row_id')
    raw, _ = read_data()
    data = raw.loc[assignments.index, ALL_ITEMS + ['STRATUM', 'PSU', 'Q27']]
    assert split.loc[data.index, 'partition'].eq('development').all()
    assert len(data) == 2591 and data.Q27.eq('1').all()
    assert data[ALL_ITEMS].notna().all().all()
    assert saved['panel'] == ALL_ITEMS and saved['dimensions'] == 4
    reference = assignments.profile.to_numpy() - 1
    reps = representations(data, saved['mca'])
    assert np.array_equal(saved['kmeans'].predict(reps['Full MCA']), reference)

    designs = [
        ('Full MCA', method, [2, 3, 4, 5])
        for method in ('K-means', 'Ward', 'Average', 'Complete')
    ] + [
        (name, 'K-means', [2, 3, 4])
        for name in reps if name != 'Full MCA'
    ]
    group_ids = data.STRATUM.astype(str) + '_' + data.PSU.astype(str)
    groups = group_ids.unique()
    rng = np.random.default_rng(SEED)
    masks = [
        group_ids.isin(rng.choice(groups, int(.8 * len(groups)), replace=False)).to_numpy()
        for _ in range(N_RESAMPLES)
    ]
    subsamples = [representations(data.loc[mask]) for mask in masks]
    indicators = binary_items(data)
    metrics, profiles, simple_agreements = [], [], []
    any_bullying = indicators[['Q24', 'Q25']].max(axis=1).to_numpy()
    any_substance = indicators[['Q42', 'Q48']].max(axis=1).to_numpy()
    for representation, method, counts in designs:
        features = reps[representation]
        partitions, tree = fit_partitions(features, method, counts)
        stability = {k: [] for k in counts}
        for mask, sub in zip(masks, subsamples):
            cuts, _ = fit_partitions(sub[representation], method, counts)
            for k in counts:
                stability[k].append(adjusted_rand_score(partitions[k][mask], cuts[k]))
        for k, labels in partitions.items():
            sizes = np.bincount(labels)
            if k == 2:
                simple_agreements.append({
                    'representation': representation, 'method': method,
                    'ari_vs_any_bullying': adjusted_rand_score(any_bullying, labels),
                    'ari_vs_any_alcohol_or_marijuana': adjusted_rand_score(any_substance, labels),
                })
            metrics.append({
                'representation': representation, 'method': method, 'k': k,
                'smallest_group_n': sizes.min(), 'smallest_group_fraction': sizes.min() / len(data),
                'ari_vs_original_two_groups': adjusted_rand_score(reference, labels),
                'mean_resample_ari': np.mean(stability[k]),
                'min_resample_ari': np.min(stability[k]),
                'silhouette': silhouette_score(features, labels, sample_size=1500,
                                               random_state=SEED),
            })
            # Order labels by school or electronic bullying prevalence for display only.
            bullying = indicators[['Q24', 'Q25']].max(axis=1)
            order = sorted(np.unique(labels), key=lambda c: bullying[labels == c].mean())
            for label, c in enumerate(order, 1):
                rates = indicators.loc[labels == c].mean()
                profiles.append({
                    'representation': representation, 'method': method, 'k': k,
                    'group': label, 'n': sizes[c],
                    'Any reported bullying': bullying[labels == c].mean(),
                    **{name: rates[item] for item, (name, _) in ITEMS.items()},
                })
        if representation == 'Full MCA' and method == 'Ward':
            fig, ax = plt.subplots(figsize=(10, 4.8), layout='constrained')
            dendrogram(tree, truncate_mode='lastp', p=16, ax=ax, color_threshold=0,
                       above_threshold_color='#315d8b')
            cut_height = (tree[-2, 2] + tree[-1, 2]) / 2
            ax.axhline(cut_height, color='#a04d2c', ls='--', label='Two-group cut')
            ax.set(title='Ward hierarchy on the four original MCA scores',
                   xlabel='Terminal branch (number of students)',
                   ylabel='Ward merge distance')
            ax.legend()
            fig.savefig(DEST / 'ward_dendrogram.png', dpi=180)
            plt.close(fig)
    pd.DataFrame(metrics).to_csv(DEST / 'method_comparison.csv', index=False)
    profile_table = pd.DataFrame(profiles)
    profile_table.to_csv(DEST / 'profile_percentages.csv', index=False)
    pd.DataFrame(simple_agreements).to_csv(DEST / 'simple_indicator_agreement.csv', index=False)
    plot_profile_comparison(profile_table)
    (DEST / 'run_details.json').write_text(json.dumps({
        'development_complete_case_n': len(data), 'resamples': N_RESAMPLES,
        'subsampling': 'Same 80% group subsamples across methods, representation and clustering refit',
        'group_count': len(groups), 'seed': SEED, 'MCA_dimensions': 4,
        'indicator_positive_codes': {q: codes for q, (_, codes) in ITEMS.items()},
    }, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
