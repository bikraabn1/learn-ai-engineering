import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

file_id = '19IfOP0QmCHccMu8A6B2fCUpFqZwCxuzO'

download_url = f'https://drive.google.com/uc?id={file_id}'

data = pd.read_csv(download_url)

# print("\nInformasi Dataset:\n")
# data.info()

# print(data.head())

data = data.drop(columns=['RowNumber', 'CustomerId', 'Surname'])

# print(data.head())

num_features = data.select_dtypes(include=[np.number])
cat_features = data.select_dtypes(include=[object])

# plt_index = 1
# plt.figure(figsize=(14, 10))

# for column in num_features.columns :
#     plt.subplot(4, 4, plt_index)
#     sns.histplot(data[column], bins=30, kde=True, color='green')
#     plt.title(f"Distribusi {column}")
#     plt_index += 1


# for column in cat_features.columns :
#     plt.subplot(4, 4, plt_index)
#     sns.countplot(y=data[column], hue=data[column], palette="tab10", legend=False)
#     plt.title(f"Distribusi {column}")
#     plt_index += 1

# plt.tight_layout()
# plt.show()

# plt.figure(figsize=(16, 9))
# correlation_matrix = num_features.corr()
# sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
# plt.title('Heatmap Korelasi')
# plt.show()

# sns.pairplot(num_features)
# plt.show()

# plt.figure(figsize=(8, 4))
# sns.countplot(x='Exited', data=data, hue='Exited', palette='viridis')
# plt.title('Distribusi Variable Target (Exited)')
# plt.show()

label_encoder = LabelEncoder()
categorical_columns = ['Geography', 'Gender']

for column in categorical_columns:
    data[column] = label_encoder.fit_transform(data[column])
    
# print(data.head())

scaler = MinMaxScaler()

x = data.drop(columns=['Exited'])
y = data['Exited']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

numeric_col = x_train.select_dtypes(include=['int64', 'float64']).columns
x_train[numeric_col] = scaler.fit_transform(x_train[numeric_col])
x_test[numeric_col] = scaler.transform(x_test[numeric_col])

# print(f"Training set shape : x train = {x_train.shape}, y train = {y_train.shape}")
# print(f"Test set shape : x test = {x_test.shape}, y test = {y_test.shape}")

knn = KNeighborsClassifier().fit(x_train, y_train)
dt = DecisionTreeClassifier().fit(x_train, y_train)
rf = RandomForestClassifier().fit(x_train, y_train)
svm = SVC().fit(x_train, y_train)
nb = GaussianNB().fit(x_train, y_train)

print("Model Training Finished")

def evaluate_model(model, x_test, y_test) :
    y_pred = model.predict(x_test)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    results = {
        'Confussion Matrix' : cm,
        'True Positive' : tp,
        'True Negative' : tn,
        'False Positive' : fp,
        'False Negative' : fn,
        'Accuracy Score' : accuracy_score(y_test, y_pred),
        'Precision Score' : precision_score(y_test, y_pred),
        'Recall Score' : recall_score(y_test, y_pred),
        'F1-Score' : f1_score(y_test, y_pred)
    }
    
    return results

results = {
    'K-Nearest Neighbor' : evaluate_model(knn, x_test, y_test),
    'Desicion Tree' : evaluate_model(dt, x_test, y_test),
    'Random Forest' : evaluate_model(rf, x_test, y_test),
    'Support Vector Machine' : evaluate_model(svm, x_test, y_test),
    'Naive Baiyes' : evaluate_model(nb, x_test, y_test)
}

summary_df = pd.DataFrame(columns=['Model, Accuracy, Precision, Recall, F1-Score'])

rows = []

for model_name, metrics in results.items() :
    rows.append({
        'Model' : model_name,
        'Accuracy' : metrics['Accuracy Score'],
        'Precision' : metrics['Precision Score'],
        'Recall' : metrics['Recall Score'],
        'F1-Score' : metrics['F1-Score']
    })
    
summary_df = pd.DataFrame(rows)

print(summary_df)