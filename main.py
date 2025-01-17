import pandas as pd
import numpy as np
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from data import X_wine, y_wine, X_mobile, y_mobile




def entropy(y):
    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / counts.sum()
    return -np.sum(probabilities * np.log2(probabilities + 1e-9))

def information_gain(X, y, attribute):
    unique_values = np.unique(X[attribute])
    weighted_entropy = 0
    for value in unique_values:
        subset = y[X[attribute] == value]
        weighted_entropy += (len(subset) / len(y)) * entropy(subset)
    return entropy(y) - weighted_entropy

def build_tree(X, y, depth=0, max_depth=None):
    if len(X.columns) == 0:
        return np.bincount(y).argmax()
    if len(np.unique(y)) == 1 or (max_depth is not None and depth == max_depth):
        return np.unique(y)[0]

    gains = {attr: information_gain(X, y, attr) for attr in X.columns}

    best_attribute = max(gains, key=gains.get)

    tree = {best_attribute: {}}
    for value in np.unique(X[best_attribute]):
        subset_X = X[X[best_attribute] == value].drop(columns=best_attribute)
        subset_y = y[X[best_attribute] == value]
        tree[best_attribute][value] = build_tree(subset_X, subset_y, depth + 1, max_depth)

    return tree















def attribute_ranking(data, target, num_trees=100, samples_per_tree=50, max_depth=None):
    attribute_counts = {attr: 0 for attr in data.columns if attr != target}

    for _ in range(num_trees):
        subset = resample(data, n_samples=samples_per_tree)
        X = subset.drop(columns=target)
        y = subset[target]
        X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

        tree = build_tree(X_train, y_train, max_depth=max_depth)
        for _, X_value in X_test.iterrows():
            predict_with_count(tree, attribute_counts, X_value)

    return sorted(attribute_counts.items(), key=lambda x: x[1], reverse=True)


def predict_with_count(tree, attribute_counts, X_value):
    if not isinstance(tree, dict):
        return tree

    attribute = next(iter(tree))
    attribute_counts[attribute] = attribute_counts.get(attribute, 0) + 1

    attribute_value = X_value[attribute]

    if attribute_value in tree[attribute]:
        return predict_with_count(tree[attribute][attribute_value], attribute_counts, X_value)
    else:
        return None



wine_data = X_wine.copy()
wine_data['quality'] = y_wine
wine_ranking = attribute_ranking(wine_data, target='quality', num_trees=50, samples_per_tree=25)
print("Ranking atrybutów (Wine):", wine_ranking)


mobile_data = X_mobile.copy()
mobile_data['price_range'] = y_mobile
mobile_ranking = attribute_ranking(mobile_data, target='price_range', num_trees=50, samples_per_tree=25)
print("Ranking atrybutów (Mobile):", mobile_ranking)
