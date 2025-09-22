import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib

# 📌 Charger le modèle entraîné
model = joblib.load("house_price_model.pkl")

st.title("🏠 Prédicteur de prix des maisons")
st.write("Entrez les caractéristiques pour obtenir une estimation du prix.")

# 📌 Champs pour les entrées utilisateur
crim = st.number_input("Taux de criminalité", min_value=0.0, value=0.1)
rm = st.number_input("Nombre moyen de pièces", min_value=1.0, value=6.0)
lstat = st.number_input("% de population faible revenu", min_value=0.0, value=12.0)

# 📌 Prédiction
if st.button("Prédire le prix"):
    features = np.array([[crim, rm, lstat] + [0]*(model.n_features_in_ - 3)])  
    prediction = model.predict(features)[0]
    st.success(f"💰 Prix estimé : {prediction:.2f} k$")

