import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import OneHotEncoder, StandardScaler, KBinsDiscretizer, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from collections import Counter

warnings.filterwarnings("ignore", category=FutureWarning)

X, y = make_classification(
        n_samples=1000, 
        n_features=15, 
        n_informative=10, 
        n_redundant=2, 
        n_clusters_per_class=1, 
        weights=[0.9], 
        flip_y=0, 
        random_state=42
    )

df = pd.DataFrame(X, columns=[f'Fitur {i}' for i in range(1, 16)])
df['Target'] = y

df['Fitur_12'] = np.random.choice(['A', 'B', 'C'], size=1000)
df['Fitur_13'] = np.random.choice(['X', 'Y', 'Z'], size=1000)

X = df.drop('Target', axis=1)
y = df['Target']

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
X_integer = X.drop(['Fitur_12', 'Fitur_13'], axis=1)
rf_model.fit(X_integer, y)

importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

threshold = 0.05
important_feature_indices = [i for i in range(len(importances)) if importances[i] >= threshold]
    
important_features = X_integer.columns[important_feature_indices]

X_important = X_integer[important_features]

X_selected = pd.concat([X_important, X['Fitur_12']], axis=1)
X_selected = pd.concat([X_selected, X['Fitur_13']], axis=1)

label_encoder = LabelEncoder()

X_selected['Fitur_12'] = label_encoder.fit_transform(X_selected['Fitur_12'])
X_selected['Fitur_13'] = label_encoder.fit_transform(X_selected['Fitur_13'])

numeric_columns = X_selected.select_dtypes(include=['int64', 'float64']).columns
numeric_columns = numeric_columns.drop(['Fitur_12', 'Fitur_13'])

X_cleaned = X_important.copy()

for col in numeric_columns : 
    Q1 = X_important[col].quantile(0.25)
    Q3 = X_important[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = X_cleaned[(X_cleaned[col] < lower_bound) | (X_cleaned[col] > upper_bound)]
    
    X_cleaned = X_cleaned.drop(outliers.index)
    y = y.drop(outliers.index)
    
smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(X_cleaned, y)

X_resampled = pd.DataFrame(X_resampled)
y_resampled = pd.Series(y_resampled, name='Target')

scaler = StandardScaler()

X_resampled[important_features] = scaler.fit_transform(X_resampled[important_features])

plt.figure(figsize=(10, 6))

for col in X_resampled.columns :
    sns.histplot(X_resampled[col], kde=True, label=col, bins=30, element='step')
    
plt.title('Distribusi Kelas setelah Scaling (Histogram)')
plt.legend()
plt.show()