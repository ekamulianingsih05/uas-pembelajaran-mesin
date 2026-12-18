import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
K_TERBAIK = 5
df = pd.read_csv("Mall_Customers.csv")
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# Bagi data SEBELUM scaling
X_train, X_test = train_test_split(X, test_size=0.2, random_state=SEED)

def buat_model(k):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=SEED)),
    ])

# Pemilihan K
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
wcss = []
for k in range(2, 11):
    skor = []
    for i_tr, i_val in cv.split(X_train):
        m = buat_model(k).fit(X_train.iloc[i_tr])
        X_val = X_train.iloc[i_val]
        skor.append(silhouette_score(m["scaler"].transform(X_val), m.predict(X_val)))
    wcss.append(buat_model(k).fit(X_train)["kmeans"].inertia_)
    print(f"K={k}  WCSS={wcss[-1]:.2f}  Silhouette CV={sum(skor)/len(skor):.3f}")

plt.figure()
plt.plot(range(2, 11), wcss, marker="o")
plt.axvline(K_TERBAIK, color="red", linestyle="--")
plt.xlabel("K"); plt.ylabel("WCSS"); plt.title("Elbow Method")
plt.savefig("elbow.png", dpi=150)

# Training final
model = buat_model(K_TERBAIK).fit(X_train)

# Evaluasi
for nama, data in [("Train", X_train), ("Test", X_test)]:
    label = model.predict(data)
    skala = model["scaler"].transform(data)
    print(nama, "Silhouette:", round(silhouette_score(skala, label), 3),
          "Davies-Bouldin:", round(davies_bouldin_score(skala, label), 3))

# Profil klaster
pusat = model["scaler"].inverse_transform(model["kmeans"].cluster_centers_)
profil = pd.DataFrame(pusat, columns=X.columns).round(1)
profil["Jumlah train"] = pd.Series(model["kmeans"].labels_).value_counts()
print(profil)

# 3 contoh prediksi
contoh = X_test.head(3).copy()
contoh["Klaster"] = model.predict(X_test.head(3))
contoh["Jarak ke pusat"] = model.transform(X_test.head(3)).min(axis=1).round(3)
print(contoh)

# Grafik klaster
plt.figure()
plt.scatter(X_test.iloc[:, 0], X_test.iloc[:, 1], c=model.predict(X_test))
plt.scatter(pusat[:, 0], pusat[:, 1], marker="X", s=200, c="red")
plt.xlabel("Annual Income (k$)"); plt.ylabel("Spending Score")
plt.title("Klaster pada Data Test")
plt.savefig("klaster_test.png", dpi=150)

joblib.dump(model, "model_kmeans.joblib")
