import pandas as pd
import numpy as np
from sklearn.utils import resample
from sklearn.model_selection import train_test_split

def categorize_into_intervals(df, num_intervals=8):
    categorized_df = df.copy()
    for column in categorized_df.columns:
        if categorized_df[column].dtype in [np.float64, np.float32, np.int64, np.int32]:
            min_val = categorized_df[column].min()
            max_val = categorized_df[column].max()
            interval_size = (max_val - min_val) / num_intervals
            bins = [min_val + i * interval_size for i in range(num_intervals + 1)]
            labels = list(range(num_intervals))
            categorized_df[column] = pd.cut(categorized_df[column], bins=bins, labels=labels, include_lowest=True)
    return categorized_df

# Load data
wine_data = pd.read_csv('WineQT.csv')
mobile_data = pd.read_csv('train.csv')

# Process wine data
X_wine = wine_data.drop(columns=['quality', 'Id'])
y_wine = wine_data['quality']

# Categorize the attributes into intervals
X_wine_categorized = categorize_into_intervals(X_wine)
# X_wine_categorized['quality'] = y_wine
print(X_wine_categorized['fixed acidity'])
print(max(X_wine_categorized['fixed acidity']))
print(min(X_wine_categorized['fixed acidity']))

X_train_wine, X_test_wine, y_train_wine, y_test_wine = train_test_split(
    X_wine_categorized, y_wine, test_size=0.2, random_state=42
)
