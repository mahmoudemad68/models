import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from typing import cast, Tuple
from imblearn.over_sampling import SMOTE

url = r"../loan.csv"
df: pd.DataFrame = pd.read_csv(url)
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode().iloc[0])
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode().iloc[0])
df['Gender'] = df['Gender'].fillna(df['Gender'].mode().iloc[0])
df['Married'] = df['Married'].fillna(df['Married'].mode().iloc[0])
df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode().iloc[0])
df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode().iloc[0])
df['Gender'] = np.where(df['Gender'] == 'Male', 1, 0)
df['Married'] = np.where(df['Married'] == 'Yes', 1, 0)
df['Dependents'] = np.where(df['Dependents'] == '3+', 3, df['Dependents'])
df['Self_Employed'] = np.where(df['Self_Employed'] == 'Yes', 1, 0)
df['Education'] = np.where(df['Education'] == 'Graduate', 1, 0)
df['Loan_Status'] = np.where(df['Loan_Status'] == 'Y', 1, 0)
le = LabelEncoder()
df['Property_Area'] = le.fit_transform(df['Property_Area'])
df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
df = df.drop(['ApplicantIncome', 'CoapplicantIncome'], axis=1)
columns_to_log = ['TotalIncome', 'LoanAmount']
df['Dependents'] = df['Dependents'].astype(int)
for col in columns_to_log:
    df[col + '_log'] = np.log(df[col] + 1)  
df = df.drop(columns=columns_to_log, axis=1)
df = df.drop_duplicates(subset='Loan_ID', keep='first')
df = df.drop('Loan_ID', axis=1)
df = cast(pd.DataFrame, df.rename(columns={"Loan_Status": "LoanStatus"}))
col = "LoanStatus"
df = cast(pd.DataFrame, df[[c for c in df.columns if c != col] + [col]])
S = df.drop(['LoanStatus',"Credit_History"], axis=1)
t = df['LoanStatus']
for i in range(0, 5):
    columns = ['LoanAmount_log', 'TotalIncome_log']
    for col in columns:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df = cast(pd.DataFrame, df[(df[col] >= lower) & (df[col] <= upper)])

    df = cast(pd.DataFrame, df.reset_index(drop=True))
df.to_csv('loan_clear.csv')
# Define features and target
X = df.drop(['LoanStatus',"Credit_History"], axis=1)
y = df['LoanStatus']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
S_train, S_test, t_train, t_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
S_train_scaled = scaler.fit_transform(S_train)
S_test_scaled = scaler.transform(S_test)
#over sampling
sm = SMOTE()
result_train: Tuple[np.ndarray, np.ndarray] = cast(Tuple[np.ndarray, np.ndarray], sm.fit_resample(X_train, y_train))
X_train_res, y_train_res = result_train
result_scaled: Tuple[np.ndarray, np.ndarray] = cast(Tuple[np.ndarray, np.ndarray], sm.fit_resample(X_train_scaled, y_train))
X_train_scaled_res, y_train_scaled_res = result_scaled

result_train: Tuple[np.ndarray, np.ndarray] = cast(Tuple[np.ndarray, np.ndarray], sm.fit_resample(S_train, t_train))
S_train_res, t_train_res = result_train
result_scaled: Tuple[np.ndarray, np.ndarray] = cast(Tuple[np.ndarray, np.ndarray], sm.fit_resample(S_train_scaled, t_train))
S_train_scaled_res, t_train_scaled_res = result_scaled


