import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor

data = fetch_california_housing()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

dtr = DecisionTreeRegressor(max_depth=50, random_state=42)
dtr.fit(X_train, y_train)

y_train_pred = dtr.predict(X_train)
y_test_pred = dtr.predict(X_test)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

train_sizes, train_scores, test_scores = learning_curve(dtr, X_train, y_train, cv=5, scoring='neg_mean_squared_error', n_jobs=1)

train_mean = -np.mean(train_scores, axis=1)
test_mean = -np.mean(test_scores, axis=1)

cross_val_scores= cross_val_score(dtr, X_train, y_train, cv=5, scoring='neg_mean_squared_error')

dtr_reg = DecisionTreeRegressor(max_depth=5, random_state=42)
dtr_reg.fit(X_train, y_train)

y_train_pred_reg = dtr_reg.predict(X_train)
y_test_pred_reg = dtr_reg.predict(X_test)

train_mse_reg = mean_squared_error(y_train, y_train_pred_reg)
test_mse_reg = mean_squared_error(y_test, y_test_pred_reg)

path = dtr.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas

dtr_pruned = DecisionTreeRegressor(random_state=42, ccp_alpha=ccp_alphas[-2])
dtr_pruned.fit(X_train, y_train)

y_train_pred_pruned = dtr_pruned.predict(X_train)
y_test_pred_pruned = dtr_pruned.predict(X_test)

train_mse_pruned = mean_squared_error(y_train, y_train_pred_pruned)
test_mse_pruned = mean_squared_error(y_test, y_test_pred_pruned)

print(f"Train MSE After Pruning : {train_mse_pruned}")
print(f"Test MSE After Pruning : {test_mse_pruned}")

X_train_aug = X_train + np.random.normal(0, 0.1, X_train.shape)

dtr_aug = DecisionTreeRegressor(max_depth=10, random_state=42)
dtr_aug.fit(X_train, y_train)

y_train_pred_aug = dtr_aug.predict(X_train)
y_test_pred_aug = dtr_aug.predict(X_test)

train_mse_aug = mean_squared_error(y_train, y_train_pred_aug)
test_mse_aug = mean_squared_error(y_test, y_test_pred_aug)

print(f"Augmented Train Data MSE : {train_mse_aug}")
print(f"Augmented Test Data MSE : {test_mse_aug}")

rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train)

y_train_pred_rf = rf.predict(X_train)
y_test_pred_rf = rf.predict(X_test)

rf_train_mse = mean_squared_error(y_train, y_train_pred_rf)
rf_test_mse = mean_squared_error(y_test, y_test_pred_rf)

print(f"Random Forest Training MSE : {rf_train_mse}")
print(f"Random Forest Testing MSE : {rf_test_mse}")