# =========================
# Import Libraries
# =========================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# App Title
# =========================
st.title("🌍 Life Expectancy Prediction App")
st.write("Predict life expectancy using socio-economic and health factors")

# =========================
# Load Dataset
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("Life Expectancy Data.csv")
    df.columns = df.columns.str.strip()  # fix column names
    return df

df = load_data()

# =========================
# Show Dataset
# =========================
st.subheader("📊 Dataset Preview")
st.write(df.head())

# =========================
# Data Cleaning
# =========================
df = df.fillna(df.mean(numeric_only=True))
df = df.dropna(subset=['Life expectancy'])

# =========================
# Features & Target
# =========================
X = df[['Adult Mortality', 'Alcohol', 'GDP', 'Schooling', 'HIV/AIDS']]
y = df['Life expectancy']

# =========================
# Train Model
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# Predictions & Metrics
# =========================
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("📈 Model Performance")
st.write(f"Mean Squared Error: {mse:.2f}")
st.write(f"R² Score: {r2:.2f}")

# =========================
# Coefficients
# =========================
st.subheader("📌 Feature Importance")

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

st.write(coefficients)

# =========================
# Plot: Actual vs Predicted
# =========================
st.subheader("📉 Actual vs Predicted")

fig, ax = plt.subplots()
ax.scatter(y_test, y_pred)
ax.set_xlabel("Actual Life Expectancy")
ax.set_ylabel("Predicted Life Expectancy")
ax.set_title("Actual vs Predicted")

st.pyplot(fig)

# =========================
# User Input Prediction
# =========================
st.subheader("🔮 Predict Life Expectancy")

adult_mortality = st.number_input("Adult Mortality", value=200.0)
alcohol = st.number_input("Alcohol Consumption", value=5.0)
gdp = st.number_input("GDP", value=5000.0)
schooling = st.number_input("Schooling", value=10.0)
hiv = st.number_input("HIV/AIDS", value=0.1)

if st.button("Predict"):
    input_data = np.array([[adult_mortality, alcohol, gdp, schooling, hiv]])
    prediction = model.predict(input_data)
    st.success(f"Predicted Life Expectancy: {prediction[0]:.2f} years")