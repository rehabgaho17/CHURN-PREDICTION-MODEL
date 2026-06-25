import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# =========================
# Load Dataset
# =========================
df = pd.read_csv("xAPI-Edu-Data.csv")

# =========================
# Create Churn Column
# =========================
df["Churn"] = (
    (df["VisITedResources"] < 30) &
    (df["Discussion"] < 20) &
    (df["StudentAbsenceDays"] == "Above-7")
).astype(int)

print("Churn Distribution:")
print(df["Churn"].value_counts())

# =========================
# Encode Categorical Columns
# =========================
le = LabelEncoder()

for column in df.select_dtypes(include="object").columns:
    df[column] = le.fit_transform(df[column])

# =========================
# Features and Target
# =========================
X = df.drop(["Class", "Churn"], axis=1)
y = df["Churn"]

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

# =========================
# Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Random Forest Model
# =========================
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\n===== RANDOM FOREST =====")
print("Accuracy:", rf_accuracy)
print(classification_report(y_test, rf_pred))

# =========================
# Gradient Boosting Model
# =========================
gb = GradientBoostingClassifier(
    n_estimators=100,
    random_state=42
)

gb.fit(X_train, y_train)

gb_pred = gb.predict(X_test)

gb_accuracy = accuracy_score(y_test, gb_pred)

print("\n===== GRADIENT BOOSTING =====")
print("Accuracy:", gb_accuracy)
print(classification_report(y_test, gb_pred))

# =========================
# Model Comparison
# =========================
print("\n===== MODEL COMPARISON =====")
print("Random Forest Accuracy:", rf_accuracy)
print("Gradient Boosting Accuracy:", gb_accuracy)

if rf_accuracy > gb_accuracy:
    best_model = rf
    best_model_name = "Random Forest"
else:
    best_model = gb
    best_model_name = "Gradient Boosting"

print("\nBest Model:", best_model_name)

# =========================
# Feature Importance
# =========================
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

print("\n===== FEATURE IMPORTANCE =====")
print(
    importance.sort_values(
        by="Importance",
        ascending=False
    )
)

# =========================
# Save Best Model
# =========================
joblib.dump(best_model, "churn_model.pkl")

print("\nModel Saved Successfully as 'churn_model.pkl'")

# =========================
# Example Prediction
# =========================
sample_user = [X.iloc[0].values]

prediction = best_model.predict(sample_user)

print("\n===== SAMPLE PREDICTION =====")

if prediction[0] == 1:
    print("User is likely to churn.")
else:
    print("User is likely to remain active.")