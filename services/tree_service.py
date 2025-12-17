import pandas as pd
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Cargar dataset
df = sns.load_dataset("penguins")
df = df.dropna()

# 2. Separar X e y
y = df["species"]
X = df.drop(columns=["species"])

categorical = ["island", "sex"]
numerical = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]

# 3. Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. DictVectorizer
train_dict = X_train[categorical + numerical].to_dict(orient="records")
test_dict = X_test[categorical + numerical].to_dict(orient="records")

dv = DictVectorizer(sparse=False)
X_train_dv = dv.fit_transform(train_dict)
X_test_dv = dv.transform(test_dict)

# 5. Escalado
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_dv)
X_test_scaled = scaler.transform(X_test_dv)

# 6. Modelo
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# 7. Evaluación
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy Logistic Regression:", accuracy)

# 8. Guardar modelo
with open("../models/logreg_penguins.pkl", "wb") as f:
    pickle.dump((dv, scaler, model), f)

print("Modelo logreg_penguins.pkl guardado correctamente")
