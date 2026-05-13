import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle

# Load dataset
df = pd.read_csv("beer-servings.csv")

# Show first rows
print(df.head())

# Dataset information
print(df.info())

# Missing values
print(df.isnull().sum())

# Duplicate values
print(df.duplicated().sum())

# Drop unnecessary columns
df = df.drop(["Unnamed: 0", "country", "continent"], axis=1)

# Remove missing values
df = df.dropna()

# Features
X = df[["beer_servings", "spirit_servings", "wine_servings"]]

# Target
y = df["total_litres_of_pure_alcohol"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model
model = LinearRegression()

# Train model
model.fit(X_train_scaled, y_train)

# Prediction
y_pred = model.predict(X_test_scaled)

# Accuracy score
score = r2_score(y_test, y_pred)

print("R2 Score:", score)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

# Save scaler
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model and scaler saved successfully!")