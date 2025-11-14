# -*- coding: utf-8 -*-
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.multioutput import MultiOutputRegressor
from catboost import CatBoostRegressor
import joblib, numpy as np, pandas as pd, os
from sklearn.model_selection import cross_val_score
from datetime import datetime

current_folder = os.getcwd()

def read_and_clean_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    cleaned = []
    for line in lines:
        line = line.strip().replace('[', '').replace(']', '').replace(',', ' ')
        try:
            cleaned.append([float(i) for i in line.split()])
        except ValueError:
            print(f"Skipping invalid line: {line}")
    return pd.DataFrame(cleaned)

train_file_path = os.path.join(current_folder, 'Obser.train_data.txt')
val_file_path   = os.path.join(current_folder, 'Obser.val_data.txt')
test_file_path  = os.path.join(current_folder, 'Obser.test_data.txt')

train_data = read_and_clean_data(train_file_path)
val_data   = read_and_clean_data(val_file_path)
test_data  = read_and_clean_data(test_file_path)


X_train, y_train = train_data.iloc[:, 4:].values, train_data.iloc[:, :4].values
X_val,   y_val   = val_data.iloc[:,   4:].values, val_data.iloc[:,   :4].values
X_test,  y_test  = test_data.iloc[:,  4:].values, test_data.iloc[:,  :4].values


mlp_model = joblib.load('mlp_model-R.pkl')
scaler    = joblib.load('mlp-scaler-R.pkl')

X_train = scaler.transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

n_iters = 300
logger_cb = CatBoostRegressor(
    task_type="GPU", devices="0",
    iterations=n_iters, depth=8, learning_rate=0.05,
    loss_function="MultiRMSE", eval_metric="MultiRMSE",
    boosting_type="Plain",
    random_seed=42,
    verbose=1,
    use_best_model=False
)

logger_cb.fit(
    X_train, y_train,
    eval_set=(X_val, y_val)
)

evals = logger_cb.get_evals_result()
train_losses = evals['learn']['MultiRMSE']
val_losses   = evals['validation']['MultiRMSE']

steps = list(range(1, n_iters + 1))
test_losses = []
print("\n# Per-iteration Test losses (computed after fit via ntree_end):")
for i in steps:
    y_pred_test_i = logger_cb.predict(X_test, ntree_end=i)
    test_mse_i = float(np.mean((y_pred_test_i - y_test) ** 2))
    test_losses.append(test_mse_i)

    print(f"{i-1}:  learn: {train_losses[i-1]:.6f}   test(val): {val_losses[i-1]:.6f}   test1: {test_mse_i:.6f}")

run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir = os.path.join(current_folder, f"gpu_stacking_run_{run_tag}")
os.makedirs(out_dir, exist_ok=True)
loss_csv_path = os.path.join(out_dir, f'losses_train_val_test_{run_tag}.csv')
pd.DataFrame({
    'Step': steps,
    'TrainLoss': train_losses,
    'ValLoss':   val_losses,
    'TestLoss':  test_losses
}).to_csv(loss_csv_path, index=False)


cb_gpu = CatBoostRegressor(
    task_type="GPU", devices="0",
    iterations=n_iters, depth=8, learning_rate=0.05,
    boosting_type="Plain",
    loss_function="RMSE", random_seed=42,
    verbose=0
)
base_learners = [
    ('mlp', mlp_model),
    ('svr', SVR(kernel='rbf', C=1.0, epsilon=0.1)),
    ('knn', KNeighborsRegressor(n_neighbors=5)),
    ('dt', DecisionTreeRegressor(random_state=42)),
    ('cb_gpu', cb_gpu)
]
stacked_model = StackingRegressor(
    estimators=base_learners,
    final_estimator=SVR(kernel='linear', C=1.0, epsilon=0.1)
)
multi_output_model = MultiOutputRegressor(stacked_model)


cv_scores = cross_val_score(multi_output_model, X_train, y_train, cv=5,
                            scoring='neg_mean_squared_error')
print(f"\nCV neg-MSE: {cv_scores}\nCV mean MSE: {-np.mean(cv_scores)}")


multi_output_model.fit(X_train, y_train)


model_path  = os.path.join(out_dir, f'stacked-R.pkl')
scaler_path = os.path.join(out_dir, f'scaler-R.pkl')
joblib.dump(multi_output_model, model_path)
joblib.dump(scaler,            scaler_path)




