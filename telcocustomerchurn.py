import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.preprocessing import StandardScaler,LabelEncoder

d=pd.read_csv(r"C:\Users\priya\OneDrive\Desktop\Pandas_dataset\WA_Fn-UseC_-Telco-Customer-Churn.csv")
df=pd.DataFrame(d)
print(df.head())
df.info()
print(df.shape)
print(df.isnull().sum())
#print(df.describe())#describes count mean std min 25,50,70 percentages of numeric data types

df.info()

print(df.isnull().sum())
#Preprocess the data before training the model(removes errors ,missed values ,converts texts into numerical values)
df.drop('customerID',axis=1,inplace=True)
print(df['TotalCharges'].dtype)
df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')
print(df['TotalCharges'].dtype)
df['TotalCharges']=df['TotalCharges'].fillna(df['TotalCharges'].median())
#Inorder to convert the object categorical values into numerical values (i.e, )
cat_cols=df.select_dtypes(include='object').columns
df=pd.get_dummies(df,columns=cat_cols,drop_first=True)
print(df.head())

df.info()
###object datatype columns

x=df.drop('Churn_Yes',axis=1)
y=df['Churn_Yes']
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=42)
model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(xtrain,ytrain)
ypred=model.predict(xtest)
accuracy=accuracy_score(ytest,ypred)
print(accuracy)
print(classification_report(ytest,ypred))
print(confusion_matrix(ytest,ypred))

