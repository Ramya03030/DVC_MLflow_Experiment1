import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Create experiment
mlflow.set_experiment("Iris Classification")

# Load dataset
data = pd.read_csv("data/iris.csv")

X = data.drop("target", axis=1)
y = data["target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Hyperparameter
n_estimators = 10

# Start MLflow run
with mlflow.start_run():

    # Train model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Prediction
    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy)

    # Log parameters
    mlflow.log_param("n_estimators", n_estimators)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    # Log model
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model"
    )