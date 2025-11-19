# ------------------------------------------------------------
# 🚗 CodeAlpha Internship Task 3: Car Price Prediction
# ------------------------------------------------------------

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# Step 2: Load Dataset
# Download dataset from Kaggle and rename it as "car data.csv"
data = pd.read_csv("car data.csv")

# Step 3: Explore Data
print("📊 First 5 Rows of Dataset:")
print(data.head())

print("\n🔍 Dataset Info:")
print(data.info())

print("\n🧮 Checking for Missing Values:")
print(data.isnull().sum())

# Step 4: Basic Visualization
plt.figure(figsize=(8,5))
sns.histplot(data['Selling_Price'], bins=20, kde=True, color='green')
plt.title("Distribution of Car Selling Prices")
plt.xlabel("Selling Price (in lakhs)")
plt.ylabel("Frequency")
plt.show()

# Step 5: Convert Categorical Data → Numeric
data = pd.get_dummies(data, drop_first=True)

# Step 6: Separate Features and Target
X = data.drop('Selling_Price', axis=1)
y = data['Selling_Price']

# Step 7: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 8: Train the Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 9: Predict on Test Data
y_pred = model.predict(X_test)

# Step 10: Evaluate Model
print("\n✅ Model Performance:")
print("R2 Score:", round(r2_score(y_test, y_pred), 3))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, y_pred), 3))

# Step 11: Compare Actual vs Predicted
df_compare = pd.DataFrame({'Actual Price': y_test, 'Predicted Price': y_pred})
print("\n🔍 Comparison of Actual vs Predicted Prices:")
print(df_compare.head())

# Step 12: Plot Actual vs Predicted Prices
plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test, y=y_pred, color='blue')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.show()

# Step 13: Predict for Custom Input (Example)
sample = X_test.iloc[0:1]
predicted_price = model.predict(sample)
print("\n🚘 Predicted Selling Price for Example Car:", round(predicted_price[0], 2), "lakhs")
