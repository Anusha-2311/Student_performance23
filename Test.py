import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

@st.cache_data
def load_data():
  df = pd.read_csv("C:/Users/vuggu/Desktop/New/student-mat.csv", sep=";")
  return df

@st.cache_resource
def train_and_prepare(df):
    X = df.drop("G3", axis=1)
    y = df["G3"]
    encoders = {}
    X_enc = X.copy()
    for col in X_enc.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X_enc[col] = le.fit_transform(X_enc[col])
        encoders[col] = le
    X_train, X_test, y_train, y_test = train_test_split(X_enc, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    importances = pd.Series(model.feature_importances_, index=X_enc.columns).sort_values(ascending=False)
    return model, encoders, importances

df = load_data()
model, encoders, importances = train_and_prepare(df)

st.title("🎓 Student Final Grade (G3) Predictor")

if st.checkbox("Show raw dataset"):
    st.dataframe(df.head(10))

st.subheader("Top Features Influencing Final Grade")
st.bar_chart(importances.head(5))

st.subheader("Predict Final Grade for a Student:")
user_input = {}
for col in df.drop(columns=["G3"]).columns:
    if df[col].dtype in ['int64', 'float64']:
        user_input[col] = st.slider(col, int(df[col].min()), int(df[col].max()), int(df[col].median()))
    else:
        user_input[col] = st.selectbox(col, df[col].unique())

if st.button("🎯 Predict Grade"):
    input_data = {}
    for col, val in user_input.items():
        if col in encoders:
            input_data[col] = encoders[col].transform([val])[0]
        else:
            input_data[col] = val
    X_in = pd.DataFrame([input_data])
    pred = model.predict(X_in)[0]
    st.success(f"Predicted Final Grade (G3): **{pred:.2f} / 20**")
