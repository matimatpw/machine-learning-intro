import pandas as pd
import numpy as np
import random
from collections import Counter
from sklearn.model_selection import train_test_split

def discretize(df, bins=4):
    discretized_df = df.copy()
    for column in df.columns:
        max_value = df[column].max()
        min_value = df[column].min()
        step = (max_value - min_value) / bins
        discretized_df[column] = np.floor((df[column] - min_value) / step).astype(int)
    return discretized_df

wine_data = pd.read_csv('WineQT.csv')
mobile_data = pd.read_csv('train.csv')

wine_data = discretize(wine_data.drop(columns=['quality']))
mobile_data = discretize(mobile_data.drop(columns=['price_range']))

X_wine = wine_data
y_wine = wine_data['quality']

X_mobile = mobile_data
y_mobile = mobile_data['price_range']

X_train_wine, X_test_wine, y_train_wine, y_test_wine = train_test_split(X_wine, y_wine, test_size=0.2, random_state=42)
X_train_mobile, X_test_mobile, y_train_mobile, y_test_mobile = train_test_split(X_mobile, y_mobile, test_size=0.2, random_state=42)

X_train_wine.to_csv('X_train_wine.csv', index=False)
X_test_wine.to_csv('X_test_wine.csv', index=False)
y_train_wine.to_csv('y_train_wine.csv', index=False)
y_test_wine.to_csv('y_test_wine.csv', index=False)

X_train_mobile.to_csv('X_train_mobile.csv', index=False)
X_test_mobile.to_csv('X_test_mobile.csv', index=False)
y_train_mobile.to_csv('y_train_mobile.csv', index=False)
y_test_mobile.to_csv('y_test_mobile.csv', index=False)

print("Dane zostały przetworzone i zapisane do plików CSV.")
