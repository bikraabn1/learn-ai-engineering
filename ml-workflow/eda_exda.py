from main import df_lencoder, df
import pandas as pd
import matplotlib.pyplot as plt

# EDA

# print(df_lencoder.head())
print('shape :')
print(df.shape)

missing_values = df_lencoder.isnull().sum()
missing_precentage = (missing_values / len(df_lencoder)) * 100

missing_data = pd.DataFrame({
    'Missing Values' : missing_values,
    'Missing Precentage' : missing_precentage
}).sort_values(by='Missing Values', ascending=False)

print('test describe mising data :')
print(missing_data[missing_data['Missing Values'] > 0])

num_vars = df_lencoder.shape[1]

n_cols = 4
n_rows = -(-num_vars)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))

axes = axes.flatten()

for i, column in enumerate(df_lencoder.columns) :
    df_lencoder[column].hist(ax=axes[i], bins=20, edgecolor='black')
    axes[i].set_title(column)
    axes[i].set_xlabel('Value')
    axes[i].set_ylabel('Frequency')
    
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])
    
plt.tight_layout()
# plt.show()