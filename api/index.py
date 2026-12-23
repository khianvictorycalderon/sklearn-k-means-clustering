
from pathlib import Path
import joblib
import pandas as pd

from flask import Flask, request


app = Flask(__name__)


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "family_background_kmeans_model.pkl"
)

model = joblib.load(MODEL_PATH)


# Features used during training

numeric_features = [
    "Medu",
    "Fedu",
    "famrel"
]

categorical_features = [
    "Mjob",
    "Fjob",
    "famsize",
    "Pstatus",
    "guardian",
    "address",
    "reason"
]

required_fields = numeric_features + categorical_features


@app.route("/health")
def home():

    return {
        "status": "Family Background K-Means Clustering AI service healthy"
    }, 200


@app.route("/api/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    # Data validation
    if not isinstance(data, dict):

        return {
            "error": "Missing or invalid request body"
        }, 400

    missing_fields = [
        field
        for field in required_fields
        if field not in data
    ]

    if missing_fields:

        return {
            "error": f"Missing required field/s: {', '.join(missing_fields)}"
        }, 400

    try:

        # Validate numerical features
        numeric_data = {}

        for field in numeric_features:

            value = data[field]

            if pd.isna(value):
                numeric_data[field] = None
            else:
                numeric_data[field] = float(value)

        # Create DataFrame using the same
        # feature names used during training
        student_data = {
            **numeric_data,
            **{
                field: data[field]
                for field in categorical_features
            }
        }

        df = pd.DataFrame([student_data])

        # Predict cluster
        prediction = int(model.predict(df)[0])

        # Calculate distances to cluster centroids
        distances = model.transform(df)[0]

        cluster_distances = {
            f"cluster_{index}": round(float(distance), 4)
            for index, distance in enumerate(distances)
        }

        # Get nearest cluster distance
        nearest_distance = float(
            distances[prediction]
        )

    except (ValueError, TypeError) as e:

        return {
            "error": f"Invalid input data: {e}"
        }, 400

    except Exception as e:

        return {
            "error": f"Prediction failed: {e}"
        }, 500

    return {
        "cluster": prediction,
        "cluster_label": f"Family Background Cluster {prediction}",
        "distances_to_clusters": cluster_distances,
        "nearest_cluster_distance": round(nearest_distance, 4),
        "total_clusters": model.named_steps["clustering"].n_clusters
    }, 200