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

print(df)