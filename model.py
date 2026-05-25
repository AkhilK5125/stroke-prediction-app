import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------
# 1. Load dataset
# -----------------------------
data = pd.read_csv(r"C:\Users\DELL\OneDrive\Desktop\Project\stroke-prediction-app\healthcare-dataset-stroke-data.csv")

# remove id column
data.drop("id", axis=1, inplace=True)

# -----------------------------
# 2. Features and target
# -----------------------------
X = data.drop("stroke", axis=1)
y = data["stroke"]

# -----------------------------
# 3. Identify column types
# -----------------------------
num_cols = X.select_dtypes(include=["int64","float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

# -----------------------------
# 4. Preprocessing
# -----------------------------
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, num_cols),
    ("cat", categorical_pipeline, cat_cols)
])

# -----------------------------
# 5. Train test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# 6. Models
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced"),
    "Gradient Boosting": GradientBoostingClassifier(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True, class_weight="balanced")
}

results = []

# -----------------------------
# 7. Train models
# -----------------------------
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)

    results.append((name, acc))

# -----------------------------
# 8. Results
# -----------------------------
results_df = pd.DataFrame(results, columns=["Model","Accuracy"])

print("\nModel Performance\n")
print(results_df)

# -----------------------------
# 9. Plot comparison
# -----------------------------
plt.figure(figsize=(8,5))
sns.barplot(x="Model", y="Accuracy", data=results_df)
plt.xticks(rotation=45)
plt.title("Model Accuracy Comparison")
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

# -----------------------------
# 10. Best model
# -----------------------------
best_model_name = results_df.sort_values("Accuracy", ascending=False).iloc[0]["Model"]

print("\nBest Model:", best_model_name)

best_model = models[best_model_name]

final_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", best_model)
])

final_model.fit(X_train, y_train)

# -----------------------------
# 11. Confusion Matrix
# -----------------------------
best_predictions = final_model.predict(X_test)

conf = confusion_matrix(y_test, best_predictions)

print("\nConfusion Matrix\n", conf)

plt.figure(figsize=(6,4))
sns.heatmap(conf, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix ({best_model_name})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# -----------------------------
# 12. Save model
# -----------------------------
joblib.dump(final_model, "stroke_model.pkl")

print("\nModel saved successfully")