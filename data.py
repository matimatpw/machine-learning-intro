import pandas as pd
import numpy as np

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

wine_data = pd.read_csv('WineQT.csv')
mobile_data = pd.read_csv('mobile.csv')

X_wine_simple = wine_data.drop(columns=['quality', 'Id'])
X_mobile_simple = mobile_data.drop(columns=['price_range'])

# Ready
X_wine = categorize_into_intervals(X_wine_simple, 8)
y_wine = wine_data['quality']

X_mobile = categorize_into_intervals(X_mobile_simple)
y_mobile = mobile_data['price_range']
