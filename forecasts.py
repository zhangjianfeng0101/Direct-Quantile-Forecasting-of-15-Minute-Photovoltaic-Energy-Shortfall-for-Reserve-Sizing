"""Distributional baselines and residual-trajectory simulation."""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from protocol import shortfall


def trees(history, cycles, target, train, evaluate, seed):
    design = np.column_stack([history, cycles])
    columns = []
    with threadpool_limits(limits=2):
        for level in (.5, .9):
            estimator = HistGradientBoostingRegressor(
                loss="quantile", quantile=level, max_iter=150, learning_rate=.07,
                max_leaf_nodes=15, min_samples_leaf=80, random_state=seed,
                early_stopping=False)
            estimator.fit(design[train], target[train])
            columns.append(estimator.predict(design[evaluate]))
    return np.sort(np.maximum(0, np.column_stack(columns)), axis=1)


def climatology(times, target, train, evaluate, seasonal):
    hours = times.hour.to_numpy()
    groups = hours + 24 * (times.month.to_numpy() % 12 // 3) if seasonal else hours
    dates = times.normalize().asi8

    def sparse(indices):
        return len(indices) < 200 or len(np.unique(dates[indices])) < 5

    predictions = np.empty((len(evaluate), 2))
    for group in np.unique(groups[evaluate]):
        pool = train[groups[train] == group]
        if sparse(pool):
            pool = train[hours[train] == group % 24]
        if sparse(pool):
            pool = train
        predictions[groups[evaluate] == group] = np.quantile(target[pool], [.5, .9])
    return predictions


def scenarios(history, point, observed, plan, train, library, evaluate):
    """Use whole residual paths for the 128 most similar historical windows."""
    if len(library) < 128 or np.intersect1d(library, evaluate).size:
        raise ValueError("Need 128 or more library windows disjoint from evaluation")
    state = np.column_stack((history[:, -1], history.std(axis=1)))
    state /= state[train].std(axis=0)
    index = cKDTree(state[library])
    residuals = observed[library] - point[library]
    result = np.empty((len(evaluate), 2))
    for left in range(0, len(evaluate), 256):
        batch = evaluate[left:left + 256]
        neighbors = index.query(state[batch], k=128)[1]
        simulated = np.maximum(0, point[batch, None, :] + residuals[neighbors])
        totals = shortfall(plan[batch, None, :], simulated)
        result[left:left + len(batch)] = np.quantile(totals, [.5, .9], axis=1).T
    return result
