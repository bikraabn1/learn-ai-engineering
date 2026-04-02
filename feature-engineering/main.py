import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import OneHotEncoder, StandardScaler, KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from collections import Counter
from sklearn.ensemble import RandomForestClassifier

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

print("Fitur yang dipilih dengan Embedded Methods (diatas ambang batas) :")

for i in important_feature_indices:
    print(f"{X_integer.columns[i]} : {importances[i]}")
    
important_features = X_integer.columns[important_feature_indices]

X_important = X_integer[important_features]

print("\n Dimensi data pelatihan dengan fitur penting : ", X_important.shape)