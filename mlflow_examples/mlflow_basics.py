import os

import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

MY_NAME = "Admin"
MY_SURNAME = "Admim"
EXPERIMENT_NAME = f"{MY_NAME}_{MY_SURNAME[0]}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
RANDOM_STATE = 42

models = {
    "LogisticRegression": LogisticRegression(random_state=RANDOM_STATE),
    "RandomForestClassifier": RandomForestClassifier(random_state=RANDOM_STATE),
    "GradientBoostingClassifier": GradientBoostingClassifier(random_state=RANDOM_STATE)
}

glob_results = {}

def download_prep(rs: int):

    df = load_iris(as_frame=True)
    X, y = df.data, df.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=rs)

    return X_train, X_test, y_train, y_test


def mlflow_exps():

    dfs = download_prep(RANDOM_STATE)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="test_run") as p_run:
        mlflow.set_tag("author", f"{MY_NAME} {MY_SURNAME}")
        for name, model in models.items():
            with mlflow.start_run(run_name=name, nested=True) as c_run:

                mlflow.log_params(model.get_params())
                
                model.fit(dfs[0], dfs[2])
                y_pred = model.predict(dfs[1])

                results = {
                    "accuracy_score": accuracy_score(dfs[3], y_pred),
                    "precision_score": precision_score(dfs[3], y_pred, average="micro"),
                    "recall_score": recall_score(dfs[3], y_pred, average="micro"),
                    "f1_score": f1_score(dfs[3], y_pred, average="micro")
                }

                mlflow.log_metrics(results)

                sig = infer_signature(dfs[1], y_pred)
                example = dfs[0].iloc[:5]
                info = mlflow.sklearn.log_model(model, "model", signature=sig, input_example=example)

                glob_results[name] = {
                    "metrics": results, 
                    "model_uri": info.model_uri,
                    "run_id": c_run.info.run_id
                }


def register_best():
    client = MlflowClient()

    best_m = max(glob_results.keys(), key=lambda x: glob_results[x]["metrics"]["accuracy_score"])
    best_metr = glob_results[best_m]["metrics"]
    best_model_uri = glob_results[best_m]["model_uri"]

    model = f"LogReg_{MY_NAME}"

    registered_model = mlflow.register_model(best_model_uri, model)

    client.transition_model_version_stage(
        name=model,
        version=registered_model.version,
        stage="Staging"
    )


def main():
    mlflow_exps()
    register_best()


if __name__ == "__main__":
    main()
