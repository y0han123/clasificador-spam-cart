"""
cart_experiments.py

- Usa el dataset 'correos_dataset.csv' (columna 'cuerpo' como texto, 'spam' como etiqueta).
- Entrena UN SOLO árbol de decisión (CART) con sklearn.tree.DecisionTreeClassifier.
- Repite 50 ejecuciones variando configuración (test_size y parámetros del árbol).
- Calcula Accuracy, F1 (clase positiva=1) y Z-score del F1 (estandarizado sobre las 50 ejecuciones).
- Grafica las 3 métricas y guarda resultados.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
import random
import os

# -------------------
# Parámetros generales
# -------------------
# Ruta del dataset (ajustada a tu ruta)
DATA_PATH = r"U:\Trabajos universidad por semestre\trabajos semestre 10\machine learning\semana 5\correos_dataset.csv"

N_RUNS = 50
RANDOM_SEED = 42
MAX_FEATURES = 5000   # para TF-IDF

# Guardar archivos en la misma carpeta del script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_PLOT = os.path.join(SCRIPT_DIR, "metrics_plot.png")
SAVE_CSV = os.path.join(SCRIPT_DIR, "results_cart_runs.csv")

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# -------------------
# Cargar y preparar datos
# -------------------
df = pd.read_csv(DATA_PATH, encoding="utf-8", low_memory=False)

# Asegurarse columnas
if "cuerpo" not in df.columns:
    raise ValueError("El dataset no contiene la columna 'cuerpo'.")
if "spam" not in df.columns:
    raise ValueError("El dataset no contiene la columna 'spam' (0=ham,1=spam).")

# Etiquetas
y = df["spam"].copy()
if y.dtype == object:
    y = y.str.lower().map(lambda v: 1 if "spam" in str(v) else 0).fillna(0).astype(int)
else:
    y = y.fillna(0).astype(int)

X_text = df["cuerpo"].fillna("").astype(str)

# Vectorizar texto (TF-IDF)
vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, stop_words='english')
X_all = vectorizer.fit_transform(X_text)
print("TF-IDF matriz:", X_all.shape)

# -------------------
# Generar configuraciones distintas para los experimentos
# -------------------
configs = []
for i in range(N_RUNS):
    test_size = random.choice([0.2, 0.25, 0.3, 0.33, 0.35, 0.4])
    max_depth = random.choice([None] + list(range(3, 16)))
    min_samples_split = random.choice([2, 4, 6, 8, 10])
    rs = RANDOM_SEED + i
    configs.append({
        "test_size": test_size,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "random_state": rs
    })

# -------------------
# Ejecutar los experimentos
# -------------------
results = []
for i, cfg in enumerate(configs, start=1):
    ts = cfg["test_size"]
    md = cfg["max_depth"]
    mss = cfg["min_samples_split"]
    rs = cfg["random_state"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y, test_size=ts, random_state=rs, stratify=y
    )

    clf = DecisionTreeClassifier(
        criterion="gini",
        max_depth=md,
        min_samples_split=mss,
        random_state=rs
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "run": i,
        "test_size": ts,
        "max_depth": md if md is not None else "None",
        "min_samples_split": mss,
        "random_state": rs,
        "accuracy": acc,
        "f1": f1
    })
    print(f"Run {i:02d}/{N_RUNS} | test={ts} | max_depth={md} | min_samples_split={mss} | acc={acc:.4f} | f1={f1:.4f}")

# -------------------
# Calcular Z-score del F1
# -------------------
f1_vals = np.array([r["f1"] for r in results])
mean_f1 = f1_vals.mean()
std_f1 = f1_vals.std(ddof=0)

if std_f1 == 0:
    z_scores = np.zeros_like(f1_vals)
else:
    z_scores = (f1_vals - mean_f1) / std_f1

for idx, r in enumerate(results):
    r["z_f1"] = float(z_scores[idx])

# Guardar CSV
df_res = pd.DataFrame(results)
df_res.to_csv(SAVE_CSV, index=False)
print(f"\nResultados guardados en: {SAVE_CSV}")

# -------------------
# Graficar resultados
# -------------------
sns.set(style="whitegrid")
plt.figure(figsize=(12, 6))

runs = df_res["run"].values
accs = df_res["accuracy"].values
f1s = df_res["f1"].values
zs = df_res["z_f1"].values

ax1 = plt.gca()
ln1 = ax1.plot(runs, accs, marker='o', label='Accuracy', color='tab:blue')
ln2 = ax1.plot(runs, f1s, marker='s', label='F1 score', color='tab:orange')
ax1.set_xlabel("Ejecución")
ax1.set_ylabel("Accuracy / F1 (0-1)")
ax1.set_ylim(-0.05, 1.05)

ax2 = ax1.twinx()
ln3 = ax2.plot(runs, zs, marker='^', label='Z-score (F1)', color='tab:green')
ax2.set_ylabel("Z-score del F1 (std units)")

lns = ln1 + ln2 + ln3
labs = [l.get_label() for l in lns]
ax1.legend(lns, labs, loc='upper right')

plt.title("Comparación de métricas (50 ejecuciones) - Decision Tree (CART)")
plt.tight_layout()
plt.savefig(SAVE_PLOT, dpi=300)
print(f"Gráfica guardada en: {SAVE_PLOT}")
plt.show()

# -------------------
# Resumen estadístico
# -------------------
print("\n--- Resumen estadístico ---")
print(df_res[["accuracy","f1","z_f1"]].describe())

print("\nMedia F1: {:.4f}, Desv. estándar F1: {:.4f}".format(mean_f1, std_f1))
print("Fin del script.")
