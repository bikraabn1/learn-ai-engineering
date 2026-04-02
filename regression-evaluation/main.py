import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn import linear_model
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings('ignore', category=RuntimeWarning)

### Load data dulu wok

df_train = pd.read_csv('train.csv')

### Cleaning Dulu

# features = [col for col in df_train.columns if col not in ['id', 'FloodProbability']]

# for col in features :
#     q1 = df_train[col].quantile(0.25)
#     q3 = df_train[col].quantile(0.75)
#     iqr = q3 - q1
    
#     lower_bound = q1 - 1.5 * iqr
#     upper_bound = q3 + 1.5 * iqr
    
#     df_train[col] = np.clip(df_train[col], lower_bound, upper_bound)
    
### Split

X = df_train.drop(columns=['id', 'FloodProbability'])
y = df_train['FloodProbability']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

### Scale

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print(f"Data Train : {x_train_scaled.shape} baris")
print(f"Data Test : {x_test_scaled.shape} baris")

### LARS Training
    
lars = linear_model.Lars()
lars.fit(x_train_scaled, y_train)
pred_lars = lars.predict(x_test_scaled)
    
mae_lars = mean_absolute_error(y_test, pred_lars)
mse_lars = mean_squared_error(y_test, pred_lars)    
r2_lars = r2_score(y_test, pred_lars)

lars_result = {
    'MAE' : [mae_lars],
    'MSE' : [mse_lars],
    'R2-Score' : [r2_lars]
}

df_lars_result = pd.DataFrame(lars_result, index=['Lars'])
print(df_lars_result)

### Linear Regression

lr = LinearRegression()
lr.fit(x_train_scaled, y_train)
pred_lr = lr.predict(x_test_scaled)

mae_lr = mean_absolute_error(y_test, pred_lr)
mse_lr = mean_squared_error(y_test, pred_lr)    
r2_lr = r2_score(y_test, pred_lr)

lr_result = {
    'MAE' : [mae_lr],
    'MSE' : [mse_lr],
    'R2-Score' : [r2_lr]
}

df_lr_result = pd.DataFrame(lr_result, index=['Linear Regression'])
print(df_lr_result)

### Gradient Boosting Regressor

GBR = HistGradientBoostingRegressor(random_state=14213)
GBR.fit(x_train_scaled, y_train)
pred_GBR = GBR.predict(x_test_scaled)

mae_GBR = mean_absolute_error(y_test, pred_GBR)
mse_GBR = mean_squared_error(y_test, pred_GBR)
r2_GBR = r2_score(y_test, pred_GBR)

GBR_result = {
    'MAE' : mae_GBR,
    'MSE' : mse_GBR,
    'R2 Score' : r2_GBR
}

df_GBR_result = pd.DataFrame(GBR_result, index=['GBR'])
print(df_GBR_result)

### Ridge(gemini recommendation)

ridge = Ridge(alpha=1.0)
ridge.fit(x_train_scaled, y_train)
pred_ridge = ridge.predict(x_test_scaled)

ridge_result = {
    'MAE' : mean_absolute_error(y_test, pred_ridge),
    'MSE' : mean_squared_error(y_test, pred_ridge),
    'R2-Score' : r2_score(y_test, pred_ridge)
}

df_ridge_result = pd.DataFrame(ridge_result, index=['Ridge :'])
print(df_ridge_result)
