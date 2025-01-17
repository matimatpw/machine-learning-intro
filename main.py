import numpy as np
import pandas as pd
from sklearn.utils import resample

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

def attribute_ranking(data, target, num_trees=100, max_depth=None):
    attribute_counts = {attr: 0 for attr in data.columns if attr != target}

    for _ in range(num_trees):
        subset = resample(data, n_samples=2)
        X = subset.drop(columns=target)
        y = subset[target]

        tree = build_tree(X, y, max_depth=max_depth)
        count_attributes(tree, attribute_counts)

    return sorted(attribute_counts.items(), key=lambda x: x[1], reverse=True)

def count_attributes(tree, attribute_counts):
    if not isinstance(tree, dict):
        return
    for attr, branches in tree.items():
        attribute_counts[attr] += 1
        for branch in branches.values():
            count_attributes(branch, attribute_counts)


def generate_dataset(num_samples=1000, num_attributes=8, random_state=42):
    np.random.seed(random_state)

    data = {}

    for i in range(num_attributes):
        data[f"Feature_{i+1}"] = np.random.uniform(0, 100, size=num_samples)

    data['Target'] = np.random.choice([0, 1], size=num_samples)

    df = pd.DataFrame(data)

    return df

if __name__ == "__main__":
    dataset = generate_dataset(num_samples=12, num_attributes=4, random_state=45)
    print(dataset.head())
    ranking = attribute_ranking(dataset, target='Target', num_trees=50)
    print("Ranking atrybutów:", ranking)