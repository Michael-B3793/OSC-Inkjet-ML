from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import joblib
import pandas as pd
import os

current_folder = os.getcwd()
print(f"Current working directory: {current_folder}")


if not os.path.exists(current_folder):
    print(f"Error: The folder {current_folder} does not exist.")
    os.makedirs(current_folder)


train_file_path = os.path.join(current_folder, 'stimulate_datatrain_data.txt')
val_file_path = os.path.join(current_folder, 'stimulate_dataval_data.txt')
test_file_path = os.path.join(current_folder, 'stimulate_datatest_data.txt')


def read_and_clean_data(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()


    cleaned_data = []
    for line in lines:
        line = line.strip().replace('[', '').replace(']', '').replace(',', '')
        try:
            cleaned_data.append([float(i) for i in line.split()])
        except ValueError:
            print(f"Skipping invalid line: {line}")

    return pd.DataFrame(cleaned_data)


train_data = read_and_clean_data(train_file_path)
val_data = read_and_clean_data(val_file_path)
test_data = read_and_clean_data(test_file_path)


X_train = train_data.iloc[:, 4:].values
y_train = train_data.iloc[:, :4].values


X_val = val_data.iloc[:, 4:].values
y_val = val_data.iloc[:, :4].values


X_test = test_data.iloc[:, 4:].values
y_test = test_data.iloc[:, :4].values


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


mlp_model = MLPRegressor(hidden_layer_sizes=(50, 50), max_iter=1000, random_state=42)


mlp_model.fit(X_train, y_train)


model_file_path = os.path.join(current_folder, 'mlp_model-R.pkl')
joblib.dump(mlp_model, model_file_path)


scaler_file_path = os.path.join(current_folder, 'mlp-scaler-R.pkl')
joblib.dump(scaler, scaler_file_path)


if os.path.exists(model_file_path):
    print(f"Model saved successfully at: {model_file_path}")
else:
    print(f"Failed to save model at: {model_file_path}")

if os.path.exists(scaler_file_path):
    print(f"Scaler saved successfully at: {scaler_file_path}")
else:
    print(f"Failed to save scaler at: {scaler_file_path}")
