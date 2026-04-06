import numpy as np 
import pandas as pd
import warnings
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
warnings.filterwarnings('ignore')

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model_underfit = DecisionTreeClassifier(max_depth=1, random_state=42)
model_underfit.fit(X_train, y_train)

y_train_pred_underfit = model_underfit.predict(X_train)
y_test_pred_underfit = model_underfit.predict(X_test)

train_acc_score = accuracy_score(y_train, y_train_pred_underfit)
test_acc_score = accuracy_score(y_test, y_test_pred_underfit)

print(f"Accuracy Score Model Underfitting Data Train : {train_acc_score}")
print(f"Accuracy Score Model Underfitting Data Test : {test_acc_score}")


model_complex = DecisionTreeClassifier(max_depth=5, random_state=42)
model_complex.fit(X_train, y_train)

y_train_pred_complex = model_complex.predict(X_train)
y_test_pred_complex = model_complex.predict(X_test)

train_acc_complex_score = accuracy_score(y_train, y_train_pred_complex)
test_acc_complex_score = accuracy_score(y_test, y_test_pred_complex)

print(f"Accuracy Score Data Training with DTR : {train_acc_complex_score}")
print(f"Accuracy Score Data Testing with DTR : {test_acc_complex_score}")


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=5)
X_pca = pca.fit_transform(X_scaled)

X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(X_pca, y, test_size=0.3, random_state=42)

complex_model_pca = DecisionTreeClassifier(max_depth=10, random_state=42)
complex_model_pca.fit(X_train_pca, y_train_pca)

y_train_pred_pca = complex_model_pca.predict(X_train_pca)
y_test_pred_pca = complex_model_pca.predict(X_test_pca)

train_acc_pca = accuracy_score(y_train_pca, y_train_pred_pca)
test_acc_pca = accuracy_score(y_test_pca, y_test_pred_pca)

print(f"Training Accuracy PCA : {train_acc_pca}")
print(f"Testing Accuracy PCA : {test_acc_pca}")

param_grid = {
    'max_depth' : [5, 10, 15],
    'min_samples_split' : [2, 5, 10],
    'min_samples_leaf' : [1, 2, 4]
}

grid_search = GridSearchCV(estimator=DecisionTreeClassifier(random_state=42), param_grid=param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_model = grid_search.best_estimator_

y_train_pred_best = best_model.predict(X_train)
y_test_pred_best = best_model.predict(X_test)

train_acc_best = accuracy_score(y_train, y_train_pred_best)
test_acc_best = accuracy_score(y_test, y_test_pred_best)

print(f"Training Accuracy (Best Model) : {train_acc_best}")
print(f"Testing Accuracy (Best Model) : {test_acc_best}")
print(f"Best Params : {best_params}")

train_sizes_u, train_scores_u, test_scores_u = learning_curve(
    model_underfit, X_train, y_train, cv=5, scoring='accuracy', train_sizes=np.linspace(0.1, 1.0, 10)
)

train_mean_u = np.mean(train_scores_u, axis=1)
test_mean_u = np.mean(test_scores_u, axis=1)

train_sizes_c, train_scores_c, test_scores_c = learning_curve(
    model_complex, X_train, y_train, cv=5, scoring='accuracy', train_sizes=np.linspace(0.1, 1.0, 10)
)

train_mean_c = np.mean(train_scores_c, axis=1)
test_mean_c = np.mean(test_scores_c, axis=1)

train_sizes_p, train_scores_p, test_scores_p = learning_curve(
    complex_model_pca, X_train_pca, y_train_pca, cv=5, scoring='accuracy', train_sizes=np.linspace(0.1, 1.0, 10)
)

train_mean_p = np.mean(train_scores_p, axis=1)
test_mean_p = np.mean(test_scores_p, axis=1)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].plot(train_sizes_u, train_mean_u, label='Training Score', color='blue')
axes[0].plot(train_sizes_u, test_mean_u, label='Validation Score', color='orange')
axes[0].set_title('Model Underfit (max_depth=1)')
axes[0].set_xlabel('Training Set Sizes')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)
axes[0].set_ylim(0.8, 1.05) 

axes[1].plot(train_sizes_c, train_mean_c, label='Training Score', color='blue')
axes[1].plot(train_sizes_c, test_mean_c, label='Validation Score', color='orange')
axes[1].set_title('Model Complex / Overfit (max_depth=5)')
axes[1].set_xlabel('Training Set Sizes')
axes[1].legend()
axes[1].grid(True)
axes[1].set_ylim(0.8, 1.05)

axes[2].plot(train_sizes_p, train_mean_p, label='Training Score', color='blue')
axes[2].plot(train_sizes_p, test_mean_p, label='Validation Score', color='orange')
axes[2].set_title('Mbuh Tapi wes di tambahi PCA')
axes[2].set_xlabel('Training Set Sizes')
axes[2].legend()
axes[2].grid(True)
axes[2].set_ylim(0.8, 1.05)

plt.tight_layout()
plt.show()