import numpy as np
from sklearn.utils import resample

NOT_FOUND_CLASS_NUMBER = 100000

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
    if len(X.columns) == 0 or (max_depth is not None and depth == max_depth):
        return np.bincount(y).argmax()
    if len(np.unique(y)) == 1 or (max_depth is not None and depth == max_depth):
        return np.unique(y)[0]

    gains = {attr: information_gain(X, y, attr) for attr in X.columns}

    best_attribute = max(gains, key=gains.get)

    tree = {best_attribute: {}}
    for value in np.unique(X[best_attribute]):
        subset_X = X[X[best_attribute] == value].drop(columns=best_attribute)
        subset_y = y[X[best_attribute] == value]
        try:
            print(best_attribute)
            print(value)
            # print(subset_X)
            # print(subset_y)
            tree[best_attribute][value] = build_tree(subset_X, subset_y, depth + 1, max_depth)
        except Exception as e:
            print(e)

    return tree

def attribute_ranking(data_train, data_test, target, num_trees=100, samples_per_tree=50):
    attribute_counts = {attr: 0 for attr in data_train.columns if attr != target}

    for _ in range(num_trees):
        subset_train = resample(data_train, n_samples=samples_per_tree)
        X_train = subset_train.drop(columns=target)
        y_train = subset_train[target]
        tree = build_tree(X_train, y_train)

        subset_test = resample(data_test, n_samples=samples_per_tree)
        X_test = subset_test.drop(columns=target)
        for _, X_value in X_test.iterrows():
            predict_with_count(tree, X_value, attribute_counts)

    return sorted(attribute_counts.items(), key=lambda x: x[1], reverse=True)


def predict_with_count(tree, X_value, attribute_counts=None):
    if not isinstance(tree, dict):
        return tree

    attribute = next(iter(tree))
    if attribute_counts:
        attribute_counts[attribute] = attribute_counts.get(attribute, 0) + 1

    attribute_value = X_value[attribute]

    if attribute_value in tree[attribute]:
        return predict_with_count(tree[attribute][attribute_value], X_value, attribute_counts)
    else:
        return NOT_FOUND_CLASS_NUMBER


def filter_attributes_by_threshold(attribute_ranking, std_factor=0.2):
    scores = np.array([score for _, score in attribute_ranking])
    mean = scores.mean()
    std_dev = scores.std()

    threshold = mean - std_factor * std_dev

    return [(attr, score) for attr, score in attribute_ranking if score >= threshold]