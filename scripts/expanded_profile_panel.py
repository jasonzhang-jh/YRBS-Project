"""Compare the original and expanded panels on a common development sample."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from analysis import MCA, PANEL, OUT, SEED, read_data, plt
from clustering_sensitivity import ITEMS

EXTRA = {
    'Q84': ('Poor mental health most/all of the time', '45'),
    'Q87': ('Mostly A or B grades', '12'),
    'Q86': ('Unstable housing (CDC indicator)', '1'),
    'Q104': ('Adult usually/always knows whereabouts', '45'),
}


def fit(data, columns):
    scores = MCA().fit(data[columns]).transform(data[columns])[:, :4]
    return KMeans(n_clusters=2, n_init=20, random_state=SEED).fit_predict(scores)


def main():
    data, _ = read_data()
    orig = pd.read_csv(OUT / 'profile_development_assignments.csv', index_col='row_id')
    fields = PANEL + list(EXTRA)
    rows = data.loc[orig.index].dropna(subset=fields)
    groups = rows.STRATUM.astype(str) + '_' + rows.PSU.astype(str)
    units = groups.unique()
    rng = np.random.default_rng(SEED)
    masks = [groups.isin(rng.choice(units, int(.8 * len(units)), replace=False))
             for _ in range(20)]
    profile = pd.DataFrame({label: rows['QN86' if q == 'Q86' else q].isin(list(codes)).astype(float)
                            for q, (label, codes) in {**ITEMS, **EXTRA}.items()})
    profile.loc[rows.QN86.isna(), EXTRA['Q86'][0]] = np.nan
    results, tables, assignments = [], {}, {}
    for name, columns in [('Original eight', PANEL), ('Expanded twelve', fields)]:
        labels = fit(rows, columns)
        assignments[name] = labels
        key = profile['School bullying'].groupby(labels).mean().sort_values().index
        table = profile.groupby(labels).mean().loc[key].T
        table.columns = [f'Group {i+1} (n={(labels == label).sum():,})' for i,label in enumerate(key)]
        tables[name] = table
        stability = [adjusted_rand_score(labels[mask], fit(rows.loc[mask], columns))
                     for mask in masks]
        results.append({'panel': name, 'n': len(rows),
                        'sizes': '/'.join(str((labels == label).sum()) for label in key),
                        'mean_resample_ari': np.mean(stability),
                        'ari_vs_original_saved_labels': adjusted_rand_score(orig.loc[rows.index,'profile'], labels)})
    agreement = adjusted_rand_score(*assignments.values())
    dest = OUT / 'expanded_profile_panel'
    dest.mkdir(exist_ok=True)
    pd.DataFrame(results).assign(ari_between_panels=agreement).to_csv(dest/'comparison.csv', index=False)
    pd.concat(tables, axis=1).to_csv(dest/'profile_rates.csv')
    print(pd.DataFrame(results).to_string(index=False), '\nBetween panels:',agreement)
    print(pd.concat(tables, axis=1).round(3).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(10,6), sharey=True, layout='constrained')
    for ax,(name,table) in zip(axes,tables.items()):
        im = ax.imshow(table, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set(xticks=[0,1], xticklabels=table.columns, yticks=range(len(table)), yticklabels=table.index, title=name)
        for (i,j),v in np.ndenumerate(table.to_numpy()):
            ax.text(j,i,'—' if pd.isna(v) else f'{v:.0%}',ha='center',va='center',color='white' if v>.57 else '#172a45')
    fig.colorbar(im,ax=axes,label='Proportion within group')
    fig.suptitle(f'What changes when we add four questions?\nSame {len(rows):,} development respondents reporting ideation')
    fig.savefig(dest/'profile_comparison.png',dpi=180)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
