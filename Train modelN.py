from __future__ import annotations

import hashlib
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import StackingRegressor

try:
    from sklearn.frozen import FrozenEstimator
except ImportError as exc:
    raise ImportError(
        "Train modelN.py requires scikit-learn >= 1.6 because it uses "
        "sklearn.frozen.FrozenEstimator to preserve the pretrained MLP."
    ) from exc

from sklearn.model_selection import cross_val_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


SCRIPT_DIR = Path(__file__).resolve().parent

OBSERVATION_TRAIN = SCRIPT_DIR / "Obser.train_data.txt"
OBSERVATION_VALIDATION = SCRIPT_DIR / "Obser.val_data.txt"
OBSERVATION_TEST = SCRIPT_DIR / "Obser.test_data.txt"
PRETRAINED_MLP_PATH = SCRIPT_DIR / "mlp_model.pkl"
PRETRAINED_SCALER_PATH = SCRIPT_DIR / "mlp-scaler.pkl"

N_BOOSTING_ITERATIONS = 300
RANDOM_STATE = 42


def read_and_clean_data(file_path: Path) -> pd.DataFrame:
    cleaned: list[list[float]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip().replace("[", "").replace("]", "").replace(",", " ")
            if not text:
                continue
            try:
                values = [float(value) for value in text.split()]
            except ValueError as exc:
                raise ValueError(
                    f"Invalid numerical record in {file_path}, line {line_number}: {line!r}"
                ) from exc
            if len(values) != 9:
                raise ValueError(
                    f"Expected 9 columns in {file_path}, line {line_number}; found {len(values)}."
                )
            cleaned.append(values)

    if not cleaned:
        raise ValueError(f"No valid numerical records were found in {file_path}.")
    return pd.DataFrame(cleaned)


def file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_catboost_base() -> CatBoostRegressor:
    return CatBoostRegressor(
        task_type="GPU",
        devices="0",
        iterations=N_BOOSTING_ITERATIONS,
        depth=8,
        learning_rate=0.05,
        boosting_type="Plain",
        loss_function="RMSE",
        random_seed=RANDOM_STATE,
        verbose=0,
    )


def main() -> None:
    required_files = (
        OBSERVATION_TRAIN,
        OBSERVATION_VALIDATION,
        OBSERVATION_TEST,
        PRETRAINED_MLP_PATH,
        PRETRAINED_SCALER_PATH,
    )
    for required_file in required_files:
        if not required_file.is_file():
            raise FileNotFoundError(f"Required file not found: {required_file}")

    mlp_checksum_before = file_sha256(PRETRAINED_MLP_PATH)
    scaler_checksum_before = file_sha256(PRETRAINED_SCALER_PATH)

    train_data = read_and_clean_data(OBSERVATION_TRAIN)
    validation_data = read_and_clean_data(OBSERVATION_VALIDATION)
    test_data = read_and_clean_data(OBSERVATION_TEST)

    x_train = train_data.iloc[:, :4].to_numpy(dtype=float)
    y_train = train_data.iloc[:, 4:].to_numpy(dtype=float)
    x_validation = validation_data.iloc[:, :4].to_numpy(dtype=float)
    y_validation = validation_data.iloc[:, 4:].to_numpy(dtype=float)
    x_test = test_data.iloc[:, :4].to_numpy(dtype=float)
    y_test = test_data.iloc[:, 4:].to_numpy(dtype=float)

    pretrained_mlp = joblib.load(PRETRAINED_MLP_PATH)
    pretrained_scaler = joblib.load(PRETRAINED_SCALER_PATH)

    if getattr(pretrained_mlp, "n_outputs_", None) != y_train.shape[1]:
        raise ValueError(
            "The pretrained MLP output dimension does not match the observation targets: "
            f"{getattr(pretrained_mlp, 'n_outputs_', None)} != {y_train.shape[1]}."
        )

    x_train_scaled = pretrained_scaler.transform(x_train)
    x_validation_scaled = pretrained_scaler.transform(x_validation)
    x_test_scaled = pretrained_scaler.transform(x_test)

    pretrained_weights_before = [weights.copy() for weights in pretrained_mlp.coefs_]
    frozen_pretrained_mlp = FrozenEstimator(pretrained_mlp)

    logger_cb = CatBoostRegressor(
        task_type="GPU",
        devices="0",
        iterations=N_BOOSTING_ITERATIONS,
        depth=8,
        learning_rate=0.05,
        loss_function="MultiRMSE",
        eval_metric="MultiRMSE",
        boosting_type="Plain",
        random_seed=RANDOM_STATE,
        verbose=1,
        use_best_model=False,
    )
    logger_cb.fit(
        x_train_scaled,
        y_train,
        eval_set=(x_validation_scaled, y_validation),
    )

    evaluations = logger_cb.get_evals_result()
    train_losses = evaluations["learn"]["MultiRMSE"]
    validation_losses = evaluations["validation"]["MultiRMSE"]

    steps = list(range(1, N_BOOSTING_ITERATIONS + 1))
    test_losses: list[float] = []
    print("\nPer-iteration test losses (computed post hoc via ntree_end):")
    for step in steps:
        test_prediction = logger_cb.predict(x_test_scaled, ntree_end=step)
        test_mse = float(np.mean((test_prediction - y_test) ** 2))
        test_losses.append(test_mse)
        print(
            f"{step - 1}: learn={train_losses[step - 1]:.6f} "
            f"validation={validation_losses[step - 1]:.6f} test_mse={test_mse:.6f}"
        )

    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = SCRIPT_DIR / f"gpu_stacking_run_N_{run_tag}"
    output_dir.mkdir(parents=True, exist_ok=False)

    loss_csv_path = output_dir / f"losses_train_val_test_N_{run_tag}.csv"
    pd.DataFrame(
        {
            "Step": steps,
            "TrainMultiRMSE": train_losses,
            "ValidationMultiRMSE": validation_losses,
            "TestMSE": test_losses,
        }
    ).to_csv(loss_csv_path, index=False)

    base_learners = [
        ("pretrained_mlp", frozen_pretrained_mlp),
        ("svr", SVR(kernel="rbf", C=1.0, epsilon=0.1)),
        ("knn", KNeighborsRegressor(n_neighbors=5)),
        ("dt", DecisionTreeRegressor(random_state=RANDOM_STATE)),
        ("catboost", build_catboost_base()),
    ]
    stacked_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=SVR(kernel="linear", C=1.0, epsilon=0.1),
        cv=5,
    )
    multi_output_model = MultiOutputRegressor(stacked_model)

    cv_scores = cross_val_score(
        multi_output_model,
        x_train_scaled,
        y_train,
        cv=5,
        scoring="neg_mean_squared_error",
    )
    print(f"\nCV neg-MSE: {cv_scores}\nCV mean MSE: {-np.mean(cv_scores)}")

    multi_output_model.fit(x_train_scaled, y_train)

    if not all(
        np.array_equal(before, after)
        for before, after in zip(pretrained_weights_before, pretrained_mlp.coefs_)
    ):
        raise RuntimeError("The pretrained MLP weights changed unexpectedly during stacking.")

    if file_sha256(PRETRAINED_MLP_PATH) != mlp_checksum_before:
        raise RuntimeError("The pretrained MLP file was modified unexpectedly.")
    if file_sha256(PRETRAINED_SCALER_PATH) != scaler_checksum_before:
        raise RuntimeError("The pretrained scaler file was modified unexpectedly.")

    model_path = output_dir / "stackedN.pkl"
    scaler_path = output_dir / "scalerN.pkl"
    joblib.dump(multi_output_model, model_path)
    joblib.dump(pretrained_scaler, scaler_path)

    print("\nPretrained MLP reuse verified: weights and source files are unchanged.")
    print(f"Loss CSV: {loss_csv_path}")
    print(f"New stacking model: {model_path}")
    print(f"Scaler copy: {scaler_path}")


if __name__ == "__main__":
    main()
