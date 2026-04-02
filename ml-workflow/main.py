import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder

test = pd.read_csv('test.csv')
train = pd.read_csv('train.csv')

# print(train.shape)

test_missing_values = test.isnull().sum()
train_missing_values = train.isnull().sum()

#DATA CLEANING

# print(f"head : {test.head()}")
# print(f"info : {test.info()}")
# print(f"describe : {test.describe(include='all')}")
# print(f"missing values : {test_missing_values}")
# print(f"duplicates : {test.duplicated().sum()}")

# print(f"head : {train.head()}")
# print(f"info : {train.info()}")
# print(f"describe : {train.describe(include='all')}")
# print(f"missing values : {train_missing_values}")
# print(f"duplicates : {train.duplicated().sum()}")

less = train_missing_values[train_missing_values < 1000].index
over = train_missing_values[train_missing_values >= 1000].index


# print(less)
# print(over)

numeric_features = train[less].select_dtypes(include=["number"]).columns
category_features = train[less].select_dtypes(include=["object"]).columns

# print("isi numeric features :")
# print(numeric_features)

# print("isi categorical features :")
# print(category_features)


# print("sebelum di apa apain (numeric) :")
# print(test[numeric_features].isnull().sum().sort_values(ascending=False).head)

# print("sebelum di apa apain (categorical) :")
# print(test[category_features].isnull().sum().sort_values(ascending=False).head)

train[numeric_features] = train[numeric_features].fillna(train[numeric_features].median())

# print("habis di isi median :")
# print(train[numeric_features].isnull().sum().sort_values(ascending=False).head)

# print("habis di isi modus :")

for column in category_features :
    # print(f"isi modus dari categorical features column {column} : {train[column].mode()}")
    train[column] = train[column].fillna(train[column].mode()[0])

# print(train[category_features].isnull().sum().sort_values(ascending=False).head)

df = train.drop(columns=over)

# missing_values = df.isnull().sum()
# print(f"res : {missing_values[missing_values > 0]}")
    
q1_numeric = df[numeric_features].quantile(0.25)
# print(f"q1 : {q1}")
q3_numeric = df[numeric_features].quantile(0.75)
# print(f"q3 : {q3}")
iqr_numeric = q3_numeric - q1_numeric
# print(f"iqr_numeric : {iqr_numeric}")

bottom_line_numeric = q1_numeric - 1.5 * iqr_numeric
upper_line_numeric = q3_numeric + 1.5 * iqr_numeric
# print("condition :")
# print(condition)
df_filtered_numeric = df[numeric_features].clip(lower=bottom_line_numeric, upper=upper_line_numeric, axis=1)

q1_category = df[category_features].quantile(0.25)
q3_category = df[category_features].quantile(0.75)
iqr_category = q3_category - q1_category

bottom_line_category = q1_category - 1.5 * iqr_category
upper_line_category = q3_category + 1.5 * iqr_category

df_filtered_category = df[category_features].clip(lower=bottom_line_category, upper=upper_line_category, axis=1)

df = pd.concat([df_filtered_category, df_filtered_numeric])

# print("df_filtered_numeric :")
# print(df_filtered_numeric)


category_features = df.select_dtypes(include=["object"]).columns

print(category_features)
# df = pd.concat([df_filtered_numeric, df.loc[condition, category_features]], axis=1)

# for feature in numeric_features:
#     plt.figure(figsize=(10, 6))
#     sns.boxplot(x = df[feature])
#     plt.title(f"Box plot of {feature}")
#     plt.show()
    
#STANDARISASI    
    
scaler = StandardScaler()
df[numeric_features] = scaler.fit_transform(df_filtered_numeric.shape)

#Histogram sebelum standarisasi

# plt.figure(figsize=[12, 5])
# plt.subplot(1,2,1)
# sns.histplot(train[numeric_features[3]], kde=True)
# plt.title("Histogram sebelum standarisasi")

# plt.subplot(1,2,2)
# sns.histplot(df[numeric_features[3]], kde=True)
# plt.title("Histogram setelah standarisasi")

# plt.tight_layout()
# plt.show()

#MENANGANI DUPLIKASI

# duplicates = df.duplicated()
# total_duplicates = duplicates.sum()
# print(f"baris duplikat :{total_duplicates}")
# print(df[duplicates])

#DATA ENCODING

# df_category_features = df[category_features]
# print("Data frame category features :")
# print(df_category_features)

#ONE HOT ENCODING

# df_one_hot = pd.get_dummies(df, category_features)
# print("Data frame after one hot encoding :")
# print(df_one_hot)

#LABEL ENCODING

label_encoder = LabelEncoder()
df_lencoder = pd.DataFrame(df)

for col in category_features:
    df_lencoder[col] = label_encoder.fit_transform(df[col])
    
print(df_lencoder.shape)
    
# print("Data frame after label encoding :")
# print(df_lencoder)