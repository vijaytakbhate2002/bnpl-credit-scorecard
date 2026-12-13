import json
import pickle
import dagshub
import mlflow
import mlflow.sklearn

# Connect this notebook to the same DagsHub MLflow project.
dagshub.init(
    repo_owner="vijaytakbhate2002",
    repo_name="credit-card-fraud-transaction-model",
    mlflow=True,
)

model_role = "baseline"
registered_model_name = "FraudDetectionModel"
mlflow.set_experiment("fraud-detection-model-comparison")
artifact_dir = project_root / "model_development" / "artifacts"
artifact_dir.mkdir(parents=True, exist_ok=True)

with mlflow.start_run(run_name=f"{model_role}-xgboost") as active_run:
    # Log the estimator settings and the feature/threshold context for this comparison.
    classifier_params = model_pipeline.named_steps["classifier"].get_params(deep=False)
    loggable_params = {
        key: value for key, value in classifier_params.items()
        if isinstance(value, (str, int, float, bool))
    }
    loggable_params.update({
        "model_role": model_role,
        "feature_count": len(selected_features),
        "prediction_threshold": float(prediction_threshold),
    })
    mlflow.log_params(loggable_params)
    mlflow.set_tags({
        "model_role": model_role,
        "model_framework": "xgboost_sklearn_pipeline",
        "selection_metric": "test_gini",
        "registered_model_name": registered_model_name,
    })

    # Log validation and test metrics as native MLflow metrics.
    for split_name, result in evaluation_results.items():
        mlflow.log_metrics({
            f"{split_name}_{metric_name}": float(metric_value)
            for metric_name, metric_value in result["metrics"].items()
            if isinstance(metric_value, (int, float))
        })

    # Keep an individual pickle file for every MLflow run.
    run_model_pkl_path = artifact_dir / f"{model_role}_model_{active_run.info.run_id}.pkl"
    with run_model_pkl_path.open("wb") as model_file:
        pickle.dump(model_pipeline, model_file, protocol=pickle.HIGHEST_PROTOCOL)

    # Attach structured metrics and evaluation reports to this run.
    run_artifact_paths = [
        artifact_dir / "evaluation_metrics.json",
        artifact_dir / "evaluation_metrics.csv",
        artifact_dir / "classification_reports.json",
        artifact_dir / "selected_features.json",
        artifact_dir / "feature_importance.csv",
        artifact_dir / "confusion_matrix_validation.csv",
        artifact_dir / "confusion_matrix_test.csv",
        run_model_pkl_path,
    ]
    for artifact_path in run_artifact_paths:
        if artifact_path.is_file():
            mlflow.log_artifact(str(artifact_path), artifact_path="evaluation_artifacts")

    # Register each trained pipeline as a version under the shared name. Compare versions
    # using the logged test_gini metric and select the best version in the MLflow registry.
    model_info = mlflow.sklearn.log_model(
        sk_model=model_pipeline,
        name="model",
        registered_model_name=registered_model_name,
        skops_trusted_types=[
            "numpy.dtype",
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
        ],
    )
    registered_version = getattr(model_info, "registered_model_version", None)
    if registered_version is not None:
        mlflow.set_tag("registered_model_version", str(registered_version))

    print(f"Logged {model_role} run: {active_run.info.run_id}")
    print(f"Registered model: {registered_model_name}, version: {registered_version}")
    print(f"Run-specific pickle artifact: {run_model_pkl_path}")