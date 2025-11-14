
import joblib
import numpy as np

model_path = 'stacked-R.pkl'
scaler_path = 'scaler-R.pkl'

print("Loading model:", model_path)
print("Loading scaler:", scaler_path)

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)



def get_input_vector():
    print("\nPlease enter 5 input values separated by spaces, e.g.: 1.2 3.4 5.6 7.8 9.0")
    while True:
        try:
            line = input("Input: ").strip()
            parts = line.split()
            if len(parts) != 5:
                print("You must enter exactly 5 numbers. Please try again.")
                continue
            vals = [float(x) for x in parts]
            return np.array(vals).reshape(1, -1)
        except ValueError:
            print("Invalid input. Please enter 5 numeric values.")


def predict_once():
    x = get_input_vector()

    x_scaled = scaler.transform(x)

    y_pred = model.predict(x_scaled)[0]

    out1 = round(y_pred[0], 1)
    out2 = round(y_pred[1], 1)
    out3 = round(y_pred[2], 1)


    out4 = int(round(y_pred[3]))

    print("\nPredicted output (formatted):")
    print(f"[{out1}, {out2}, {out3}, {out4}]")



if __name__ == "__main__":
    print("Model and scaler loaded. Ready to predict.")

    while True:
        predict_once()
        again = input("\nPredict again? (y/n): ").strip().lower()
        if again != 'y':
            print("Exit.")
            break
