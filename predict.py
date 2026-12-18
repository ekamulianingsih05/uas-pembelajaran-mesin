import joblib
import pandas as pd

NAMA = {0: "Reguler", 1: "Hemat", 2: "Antusias Belanja",
        3: "Prioritas", 4: "Potensial"}

model = joblib.load("model_kmeans.joblib")
baru = pd.DataFrame({"Annual Income (k$)": [70],
                     "Spending Score (1-100)": [80]})
k = model.predict(baru)[0]
print("Klaster:", k, "-", NAMA[k])
