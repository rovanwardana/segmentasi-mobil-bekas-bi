import pandas as pd
import numpy as np

DROP_COLS = [
    'CLIENTNUM',
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1',
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2',
]

FEATURES = [
    'Customer_Age', 'Months_on_book', 'Credit_Limit', 'Total_Revolving_Bal',
    'Avg_Utilization_Ratio', 'Total_Trans_Amt', 'Total_Trans_Ct',
    'Total_Relationship_Count', 'Avg_Trans_Value',
]

def load_raw(path):
    return pd.read_csv(path)

def clean_data(df):
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df['Avg_Trans_Value'] = df['Total_Trans_Amt'] / df['Total_Trans_Ct']
    return df

def cap_outlier_iqr(df, kolom):
    Q1 = df[kolom].quantile(0.25)
    Q3 = df[kolom].quantile(0.75)
    IQR = Q3 - Q1
    bawah = Q1 - 1.5 * IQR
    atas = Q3 + 1.5 * IQR
    df[kolom] = df[kolom].clip(lower=bawah, upper=atas)
    return df