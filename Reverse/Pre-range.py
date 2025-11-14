import joblib
import numpy as np
import re


model_path = 'stacked-R.pkl'
scaler_path = 'scaler-R.pkl'

print("Loading model:", model_path)
print("Loading scaler:", scaler_path)

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)


def parse_range(s):
    """
    Parse range like:
    4-6
    -4--2
    3--1
    -10-5
    """
    pat = r"(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)"
    m = re.match(pat, s)
    if not m:
        raise ValueError(f"Invalid range format: {s}")
    a = float(m.group(1))
    b = float(m.group(2))
    return (a, b)


def get_input_ranges():
    print("\nPlease enter 5 input ranges, format: a-b c-d e-f g-h i-j")
    print("Example: 1.0-2.0  -4--2  3.5-4.5  40-80  20-40")
    while True:
        try:
            line = input("Input ranges: ").strip()
            parts = line.split()

            if len(parts) != 5:
                print("You must enter exactly 5 ranges. Try again.")
                continue

            ranges = [parse_range(p) for p in parts]
            return ranges

        except ValueError as e:
            print(e)
            print("Use format like: -4--2 or 3.5-4.5  etc.")


def get_output_limits():
    print("\nPlease enter 4 output ranges, format: a-b c-d e-f g-h")
    print("Example: 1.5-3.5 2.0-3.4 4.5-6.0 15-25")
    while True:
        try:
            line = input("Output ranges: ").strip()
            parts = line.split()

            if len(parts) != 4:
                print("You must enter exactly 4 ranges. Try again.")
                continue

            ranges = [parse_range(p) for p in parts]
            return ranges

        except ValueError as e:
            print(e)
            print("Use correct range format.")


def predict_range():
    input_ranges = get_input_ranges()
    output_ranges = get_output_limits()

    num_samples = 500

    samples = np.array([
        np.random.uniform(low, high, num_samples)
        for (low, high) in input_ranges
    ]).T

    samples_scaled = scaler.transform(samples)
    preds = model.predict(samples_scaled)

    min_vals = preds.min(axis=0)
    max_vals = preds.max(axis=0)

    out1 = round(min_vals[0], 1)
    out2 = round(min_vals[1], 1)
    out3 = round(min_vals[2], 1)
    out4 = int(round(max_vals[3]))

    # Apply manual output ranges
    (l1, h1), (l2, h2), (l3, h3), (l4, h4) = output_ranges

    out1 = np.clip(out1, l1, h1)
    out2 = np.clip(out2, l2, h2)
    out3 = np.clip(out3, l3, h3)
    out4 = int(np.clip(out4, l4, h4))

    print("\n===== Prediction Result (Formatted) =====")
    print(f"[{out1}, {out2}, {out3}, {out4}]")


if __name__ == "__main__":
    print("Model loaded. Ready to predict using input & output ranges.")

    while True:
        predict_range()
        again = input("\nPredict again? (y/n): ").strip().lower()
        if again != 'y':
            print("Exit.")
            break
