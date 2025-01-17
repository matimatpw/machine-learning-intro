import pandas as pd
import numpy as np
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from data import X_wine_categorized


wine_data = pd.read_csv('WineQT.csv')
mobile_data = pd.read_csv('train.csv')

X_wine_categorized
y_wine = wine_data['quality']

X_mobile = mobile_data.drop(columns=['price_range'])
y_mobile = mobile_data['price_range']

X_train_wine, X_test_wine, y_train_wine, y_test_wine = train_test_split(X_wine_categorized, y_wine, test_size=0.2, random_state=42)
X_train_mobile, X_test_mobile, y_train_mobile, y_test_mobile = train_test_split(X_mobile, y_mobile, test_size=0.2, random_state=42)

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
        subset = resample(data, n_samples=10)
        X = subset.drop(columns=target)
        y = subset[target]

        tree = build_tree(X, y, max_depth=max_depth)
        count_attributes(tree, attribute_counts)

    return sorted(attribute_counts.items(), key=lambda x: x[1], reverse=True)

def count_attributes(tree, attribute_counts):
    # print(attribute_counts)
    if not isinstance(tree, dict):
        return
    for attr, branches in tree.items():
        attribute_counts[attr] += 1
        for branch in branches.values():
            count_attributes(branch, attribute_counts)

def predict(tree, row):
    if not isinstance(tree, dict):
        return tree
    attribute = next(iter(tree))
    if row[attribute] in tree[attribute]:
        return predict(tree[attribute][row[attribute]], row)
    else:
        return None



# print(wine_data['quality'])
wine_categorized = X_wine_categorized.copy()
wine_categorized['quality'] = y_wine
# wine_data['quality'] = y_wine
wine_ranking = attribute_ranking(wine_categorized, target='quality', num_trees=50)
print("Ranking atrybutów (Wine):", wine_ranking)

# mobile_data['price_range'] = y_mobile
# mobile_ranking = attribute_ranking(mobile_data, target='price_range', num_trees=50)
# print("Ranking atrybutów (Mobile):", mobile_ranking)


# print(X_train_wine)
# print(y_train_wine)