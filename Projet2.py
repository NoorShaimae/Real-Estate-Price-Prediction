# 📌 Importation des librairies
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 📌 1. Chargement du dataset
url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
data = pd.read_csv(url)
print("✅ Dataset chargé avec succès !")
print(data.head())

# 📌 2. Analyse des données
print(data.info())
print(data.describe())

# 📌 3. Visualisation de la corrélation
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Corrélation entre les variables")
plt.show()

# 📌 4. Préparation des données
X = data.drop("medv", axis=1)  # Variables explicatives
y = data["medv"]               # Variable cible (prix maison)

# Séparation en train et test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 📌 5. Création et entraînement du modèle
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 📌 6. Évaluation du modèle
y_pred = model.predict(X_test)
import numpy as np
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"📊 RMSE : {rmse:.2f}")
print(f"📊 R² Score : {r2:.2f}")

# 📌 7. Visualisation des résultats
plt.scatter(y_test, y_pred, alpha=0.7, color="blue")
plt.xlabel("Prix réels")
plt.ylabel("Prix prédits")
plt.title("Prédiction des prix des maisons")
plt.show()

import joblib
joblib.dump(model, "house_price_model.pkl")
