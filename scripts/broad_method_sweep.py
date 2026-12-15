"""Compare broad clustering methods on the same YRBS development respondents."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from analysis import OUT, SEED, plt, read_data
from latent_class_profiles import encode, fit

DEST = OUT / 'broad_method_sweep'
EXCLUDED = {'Q4', 'Q5', 'Q27', 'Q28', 'Q29', 'Q30'}
CONTINUOUS = {'Q6', 'Q7'}
FOLLOWUPS = {'Q57', 'Q58', 'Q59', 'Q60', 'Q61', 'Q62', 'Q63', 'Q94'}
INDICATORS = {
    'School bullying': ('Q24', '1'),
    'Electronic bullying': ('Q25', '1'),
    'Persistent sadness': ('Q26', '1'),
    'Ever used a vaping product': ('Q35', '1'),
    'Recent alcohol use': ('Q42', '234567'),
    'Recent marijuana use': ('Q48', '23456'),
    'Ever had sexual intercourse': ('Q56', '1'),
    'Short sleep (≤5 hours)': ('Q85', '12'),
    'Unstable housing': ('QN86', '1'),
    'Feels close to people at school': ('Q103', '12'),
}


def prepare(raw):
    data = raw.copy()
    for q in CONTINUOUS:
        values = data[q]
        # The CDC SAS layout uses implied decimals for numeric values without a dot.
        data[q] = pd.to_numeric(values) / np.where(
            values.str.contains('.', regex=False, na=False), 1, 100
        )
    return data


def coordinates(data):
    blocks = []
    for q in data:
        observed = data[q].notna().to_numpy()
        if q in CONTINUOUS:
            v = data[q].to_numpy()
            z = (v - np.nanmean(v)) / np.nanstd(v)
            blocks.append(np.nan_to_num(z)[:, None])
        else:
            g = pd.get_dummies(data[q], dtype=float).to_numpy()
            p = g[observed].mean(axis=0)
            if len(p) <= 1:
                continue
            block = (g - p) / np.sqrt(p * (len(p) - 1))
            block[~observed] = 0
            blocks.append(block)
    return TruncatedSVD(n_components=12, random_state=SEED).fit_transform(np.hstack(blocks))


def gower_distance(data):
    n = len(data)
    distance = np.zeros((n,n), dtype=np.float32)
    count = np.zeros((n,n), dtype=np.uint16)
    for q in data:
        v = data[q]
        observed = v.notna().to_numpy()
        valid = observed[:, None] & observed
        if q in CONTINUOUS:
            v = v.to_numpy()
            span = np.nanmax(v) - np.nanmin(v)
            if not span:
                continue
            gap = np.abs(v[:, None] - v) / span
            distance += np.where(valid, gap, 0)
        else:
            codes = pd.factorize(v)[0]
            distance += (codes[:, None] != codes) & valid
        count += valid
    if np.any(count == 0):
        raise ValueError('Some student pairs share no observed questions.')
    distance /= count
    np.fill_diagonal(distance, 0)
    return distance


def run_methods(z, gower):
    result = {}
    counts = [2,3,4,5]
    for method in ('Ward', 'Average', 'Complete', 'Single', 'Gower average', 'Gower complete'):
        if method.startswith('Gower'):
            tree = linkage(squareform(gower, checks=False), method=method.split()[1])
        else:
            tree = linkage(z, method=method.lower())
        cuts = cut_tree(tree, n_clusters=counts)
        for i,k in enumerate(counts):
            result[method,str(k)] = cuts[:,i]
    for k in counts:
        result['K-means',str(k)] = KMeans(n_clusters=k,n_init=20,random_state=SEED).fit_predict(z)
        result['Gaussian mixture',str(k)] = GaussianMixture(
            n_components=k,n_init=4,reg_covar=1e-5,random_state=SEED).fit_predict(z)
        result['Spectral',str(k)] = SpectralClustering(
            n_clusters=k,affinity='nearest_neighbors',n_neighbors=30,
            assign_labels='cluster_qr',random_state=SEED).fit_predict(z)
    for size in (68,170,340):
        for neighbors in (10,25,50):
            result['HDBSCAN',f'{size}/{neighbors}'] = HDBSCAN(
                min_cluster_size=size,min_samples=neighbors,copy=True).fit_predict(z)
    return result


def main():
    raw, labels = read_data()
    split = pd.read_csv(OUT/'split.csv',index_col='row_id')
    dev = raw.loc[split.index[split.partition.eq('development')]].query("Q27 == '1'")
    fields = [f'Q{i}' for i in range(1,108) if f'Q{i}' not in EXCLUDED] + ['RACEETH']
    assert len(fields)==102 and len(dev)==3397
    data = prepare(dev[fields])
    for key in CONTINUOUS:
        print(key, data[key].describe()[['min','50%','max']].round(3).to_dict(),flush=True)
    metrics, profiles, agreements, coverage, lca_metrics, lca_profiles = [], [], [], [], [], []
    DEST.mkdir(exist_ok=True)
    for name, frame in {
        '102 inputs':data,
        '94 without sexual follow-ups':data.drop(columns=sorted(FOLLOWUPS)),
    }.items():
        z = coordinates(frame)
        gower = gower_distance(frame)
        fits = run_methods(z,gower)
        reference = fits['K-means','2']
        for (method,setting), y in fits.items():
            assigned = y>=0
            sizes = pd.Series(y[assigned]).value_counts().sort_values(ascending=False)
            use_gower = method.startswith('Gower')
            sil = np.nan
            if len(sizes)>1:
                selected = np.flatnonzero(assigned)
                selected = np.random.default_rng(SEED).choice(
                    selected, size=min(1500,len(selected)), replace=False)
                if 1 < np.unique(y[selected]).size < len(selected):
                    values = gower[np.ix_(selected,selected)] if use_gower else z[selected]
                    sil = silhouette_score(values,y[selected],metric='precomputed' if use_gower else 'euclidean')
            metrics.append(dict(panel=name,inputs=frame.shape[1],method=method,setting=setting,
                                groups=len(sizes),group_sizes='/'.join(map(str,sizes)),
                                assigned_fraction=assigned.mean(),min_share=(min(sizes)/len(y) if len(sizes) else 0),
                                silhouette=sil,ari_vs_kmeans2_assigned=(adjusted_rand_score(reference[assigned],y[assigned]) if len(sizes)>1 else np.nan)))
            assert sum(sizes)+sum(~assigned)==len(dev)
            for display,(label,size) in enumerate(sizes.items(),1):
                members = y==label
                for label_name,(q,codes) in INDICATORS.items():
                    eligible = members & dev[q].notna().to_numpy()
                    positives = (eligible & dev[q].isin(list(codes)).to_numpy()).sum()
                    profiles.append(dict(panel=name,method=method,setting=setting,group=display,n=size,
                                         indicator=label_name,observed=eligible.sum(),yes=positives,
                                         rate=positives/eligible.sum() if eligible.any() else np.nan))
        subset = {m:y for (m,s),y in fits.items() if s=='2'}
        for (a,x),(b,y) in combinations(subset.items(),2):
            agreements.append(dict(panel=name,method_a=a,method_b=b,ARI=adjusted_rand_score(x,y)))
        coverage.extend(dict(panel=name,field=q,label=labels.get(q,q),missing=frame[q].isna().mean()) for q in frame)
        print('Completed distance-based and continuous-mixture methods:',name,flush=True)
        categorical = frame.drop(columns=sorted(CONTINUOUS))
        matrix, edges = encode(categorical)
        for k in range(1,6):
            ll, posterior, _, _, converged = fit(matrix, edges, k, SEED+k, starts=8)
            y = posterior.argmax(axis=1)
            sizes = pd.Series(y).value_counts().sort_values(ascending=False)
            bic = -2*ll + (k-1+k*sum(np.diff(edges)-1))*np.log(len(y))
            lca_metrics.append(dict(panel=name,inputs=categorical.shape[1],k=k,BIC=bic,
                                    converged=converged,sizes='/'.join(map(str,sizes)),
                                    ari_vs_kmeans2=adjusted_rand_score(reference,y)))
            for display,(label,size) in enumerate(sizes.items(),1):
                for description,(q,codes) in INDICATORS.items():
                    eligible = (y==label) & dev[q].notna().to_numpy()
                    hits = (eligible & dev[q].isin(list(codes)).to_numpy()).sum()
                    lca_profiles.append(dict(panel=name,k=k,group=display,n=size,
                                             indicator=description,observed=eligible.sum(),yes=hits,
                                             rate=hits/eligible.sum() if eligible.any() else np.nan))
        print('Completed categorical latent class analysis:',name,flush=True)
    pd.DataFrame(metrics).to_csv(DEST/'method_comparison.csv',index=False)
    pd.DataFrame(profiles).to_csv(DEST/'profile_rates.csv',index=False)
    pd.DataFrame(agreements).to_csv(DEST/'two_group_agreement.csv',index=False)
    pd.DataFrame(coverage).to_csv(DEST/'inputs.csv',index=False)
    pd.DataFrame(lca_metrics).to_csv(DEST/'lca_comparison.csv',index=False)
    pd.DataFrame(lca_profiles).to_csv(DEST/'lca_profile_rates.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
