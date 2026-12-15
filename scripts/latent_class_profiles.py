"""Exploratory categorical latent class models with observed-response likelihood."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from analysis import OUT, PANEL, SEED, read_data
from expanded_profile_panel import EXTRA
from clustering_sensitivity import ITEMS

DEST = OUT / 'latent_class_profiles'


def encode(frame):
    blocks = [pd.get_dummies(frame[q], dtype=float).to_numpy() for q in frame]
    return np.hstack(blocks), np.cumsum([0] + [b.shape[1] for b in blocks])


def fit(matrix, edges, k, seed, starts=16):
    """Fit a product-categorical mixture; missing responses are all-zero blocks."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        probabilities = rng.dirichlet(np.ones(k), size=len(matrix))
        for iteration in range(450):
            counts = probabilities.T @ matrix + 1e-10
            totals = np.add.reduceat(counts, edges[:-1], axis=1)
            item_prob = counts / np.repeat(totals, np.diff(edges), axis=1)
            shares = probabilities.mean(axis=0)
            joint = matrix @ np.log(item_prob.T) + np.log(shares)
            normalizer = logsumexp(joint, axis=1)
            new_ll = normalizer.sum()
            probabilities = np.exp(joint - normalizer[:, None])
            if iteration and new_ll - ll < 1e-5:
                break
            ll = new_ll
        candidate = (new_ll, probabilities, shares, item_prob, iteration < 449)
        if best is None or (candidate[-1], candidate[0]) > (best[-1], best[0]):
            best = candidate
    return best


def main():
    raw, _ = read_data()
    split = pd.read_csv(OUT/'split.csv', index_col='row_id')
    dev = raw.loc[split.index[split.partition.eq('development')]].query("Q27 == '1'")
    full = dev[PANEL + list(EXTRA)]
    assert full.notna().any(axis=1).all()
    # Preserve one observed yes even if the other bullying item is missing.
    bullying = full[['Q24','Q25']]
    combined = pd.Series(pd.NA, index=dev.index, dtype='string')
    combined.loc[bullying.eq('2').all(axis=1)] = '2'
    combined.loc[bullying.eq('1').any(axis=1)] = '1'
    panels = {'8 items': full[PANEL], '12 items': full,
              '11 items, combined bullying': full.drop(columns=['Q24','Q25']).assign(bullying=combined)}
    DEST.mkdir(exist_ok=True)
    metrics, profiles, agreement = [], [], []
    fits = {}
    for name, frame in panels.items():
        matrix, edges = encode(frame)
        for k in range(1,7):
            ll, post, shares, item_prob, converged = fit(matrix, edges, k, SEED+k)
            bic = -2*ll + (k-1+k*sum(np.diff(edges)-1))*np.log(len(frame))
            order = np.argsort(-shares)
            labels = post.argmax(axis=1)
            metrics.append(dict(panel=name,k=k,BIC=bic,log_likelihood=ll,converged=converged,
                                sizes='/'.join(str(sum(labels==c)) for c in order),
                                mean_max_posterior=post.max(axis=1).mean()))
            for display, c in enumerate(order,1):
                for q, (label,codes) in {**ITEMS,**EXTRA}.items():
                    v = dev.QN86 if q=='Q86' else dev[q]
                    mask = (labels == c) & v.notna()
                    profiles.append(dict(panel=name,k=k,group=display,n=sum(labels==c),
                                         indicator=label,observed_n=mask.sum(),
                                         observed_rate=v[mask].isin(list(codes)).mean()))
            fits[name,k] = labels
        print(name,flush=True)
    for k in range(2,7):
        agreement.append(dict(k=k,ari_12_vs_11=adjusted_rand_score(fits['12 items',k],
                                              fits['11 items, combined bullying',k])))
    pd.DataFrame(metrics).to_csv(DEST/'model_comparison.csv',index=False)
    pd.DataFrame(profiles).to_csv(DEST/'observed_profiles.csv',index=False)
    pd.DataFrame(agreement).to_csv(DEST/'panel_agreement.csv',index=False)
    print(pd.DataFrame(metrics).round(3).to_string(index=False))
    print(agreement)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
