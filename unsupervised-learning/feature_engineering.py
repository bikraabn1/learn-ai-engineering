import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Bikin 100 baris data, 10 fitur, tapi cuma 3 fitur yang ada polanya (nyambung ke target y)
X_array, y = make_classification(n_samples=100, n_features=10, n_informative=3, random_state=42)
X = pd.DataFrame(X_array, columns=[f"Fitur_{i}" for i in range(1, 11)])

filter_selector = SelectKBest(score_func=f_classif, k=3)

X_filter = filter_selector.fit_transform(X, y)

print("Skor tiap fitur:\n", filter_selector.scores_)
print("Data setelah Filter Method:", X_filter.shape) # Output: (100, 3)

logistic_regression = LogisticRegression()

wrapper_selector = RFE(estimator=logistic_regression, n_features_to_select=3)

X_wrapper = wrapper_selector.fit_transform(X, y)

print("Ranking fitur (Angka 1 berarti fitur terpilih):\n", wrapper_selector.ranking_)
print("Data setelah Wrapper Method:", X_wrapper.shape) # Output: (100, 3)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X, y)

importances = rf_model.feature_importances_

df_importances = pd.DataFrame({'Feature' : X.columns, 'Importances' : importances})
df_importances = df_importances.sort_values(by='Importances', ascending=False)

print("Ranking fitur dari Random Forest \n", df_importances.head(3))