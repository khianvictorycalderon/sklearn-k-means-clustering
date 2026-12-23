
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


DATASET_PATH = "dataset/family_background_sample.csv"
MODEL_SAVE_PATH = "models/family_background_kmeans_model.pkl"


# Number of clusters
N_CLUSTERS = 4


# Loading dataset
print("Preparing dataset...")

df = pd.read_csv(
    DATASET_PATH,
    sep=None,
    engine="python"
)


# Features
# Only family background-related features
# are selected for clustering.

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

feature_columns = numeric_features + categorical_features

X = df[feature_columns]


# Train / test split
X_train, X_test = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)


# Preprocessing
preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]),
        numeric_features
    ),
    (
        "categorical",
        Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]),
        categorical_features
    )
])


# Machine learning pipeline
model = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),
    (
        "clustering",
        KMeans(
            n_clusters=N_CLUSTERS,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=42
        )
    )
])


# Training
print("Training the Family Background K-Means model...")

model.fit(X_train)


# Evaluation
print("Evaluating model...")

train_clusters = model.predict(X_train)

test_clusters = model.predict(X_test)


# Inertia
inertia = model.named_steps["clustering"].inertia_


# Silhouette Score
X_train_transformed = (
    model.named_steps["preprocessor"].transform(X_train)
)

if (
    len(set(train_clusters)) > 1
    and len(set(train_clusters)) < len(train_clusters)
):

    silhouette = silhouette_score(
        X_train_transformed,
        train_clusters
    )

else:
    silhouette = -1


print(f"Number of Clusters: {N_CLUSTERS}")
print(f"Inertia: {inertia:.2f}")
print(f"Silhouette Score: {silhouette:.4f}")


# Cluster distribution
print("\nCluster Distribution:")

cluster_distribution = pd.Series(
    train_clusters
).value_counts().sort_index()

for cluster, count in cluster_distribution.items():

    print(
        f"Cluster {cluster}: {count} students"
    )


# Save model
print("\nSaving model...")

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_SAVE_PATH
)

print(f"Model saved to: {MODEL_SAVE_PATH}")