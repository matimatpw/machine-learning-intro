import pandas as pd
import numpy as np
import random
from collections import Counter
from sklearn.model_selection import train_test_split


wine_data = pd.read_csv('WineQT.csv')
mobile_data = pd.read_csv('train.csv')

X_wine = wine_data.drop(columns=['quality'])
y_wine = wine_data['quality']

X_mobile = mobile_data.drop(columns=['price_range'])
y_mobile = mobile_data['price_range']

X_train_wine, X_test_wine, y_train_wine, y_test_wine = train_test_split(X_wine, y_wine, test_size=0.2, random_state=42)
X_train_mobile, X_test_mobile, y_train_mobile, y_test_mobile = train_test_split(X_mobile, y_mobile, test_size=0.2, random_state=42)

class DecisionTree:
    def __init__(self):
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build_tree(X, y)

    def _build_tree(self, X, y):
        if len(set(y)) == 1:
            return y.iloc[0]
        best_feature = self._choose_best_feature(X, y)
        tree = {best_feature: {}}
        for value in set(X[best_feature]):
            sub_X = X[X[best_feature] == value]
            sub_y = y[X[best_feature] == value]
            tree[best_feature][value] = self._build_tree(sub_X.drop(columns=[best_feature]), sub_y)
        return tree

    def _choose_best_feature(self, X, y):
        return X.columns[random.randint(0, len(X.columns) - 1)]

    def predict(self, X):
        return [self._predict_single(x) for _, x in X.iterrows()]

    def _predict_single(self, x):
        node = self.tree
        while isinstance(node, dict):
            feature = next(iter(node))
            node = node[feature].get(x[feature], random.choice(list(node[feature].values())))
        return node

def attribute_ranking(X, y, n_iterations=100):
    attribute_counter = Counter()
    for _ in range(n_iterations):
        X_sample = X.sample(frac=0.5, replace=True)
        y_sample = y.loc[X_sample.index]
        tree = DecisionTree()
        tree.fit(X_sample, y_sample)
        attribute_counter.update(tree.tree.keys())
    return attribute_counter.most_common()

wine_ranking = attribute_ranking(X_train_wine, y_train_wine)
print("Wine Quality Attribute Ranking:", wine_ranking)

mobile_ranking = attribute_ranking(X_train_mobile, y_train_mobile)
print("Mobile Price Attribute Ranking:", mobile_ranking)
