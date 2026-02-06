
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error,accuracy_score


# ---------- Load Dataset ----------
df = pd.read_csv("Walmart.csv")

# ---------- Select Feature & Target ----------
X = df[['Store']]
y = df['Weekly_Sales']

# ---------- Train-Test Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------- Train Linear Regression Model ----------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------- Prediction ----------
y_pred = model.predict(X_test)

# ---------- Evaluation ----------
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("===== MODEL RESULTS =====")
print("R² Score:", r2)
print("Mean Squared Error:", mse)
print("Slope (m):", model.coef_[0])
print("Intercept (c):", model.intercept_)

