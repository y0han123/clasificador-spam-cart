# Experimentos con Árboles de Decisión (CART) - Machine Learning

Este proyecto implementa un experimento de **clasificación de correos electrónicos (spam vs no spam)** utilizando un **árbol de decisión (CART)**.  
El objetivo es medir el desempeño del modelo en distintas configuraciones y analizar las métricas de **Accuracy**, **F1-score** y **Z-score del F1** a lo largo de múltiples ejecuciones.

## Archivos principales
- `cart_experiments.py` → Script principal que ejecuta los experimentos.
- `correos_dataset.csv` → Dataset con correos electrónicos, contiene al menos:
  - `cuerpo`: texto del correo.
  - `spam`: etiqueta (0 = no spam, 1 = spam).
- `results_cart_runs.csv` → Archivo CSV generado automáticamente con los resultados de las 50 ejecuciones.
- `metrics_plot.png` → Gráfico con la comparación de métricas generada al finalizar el script.

##  Cómo ejecutar el programa
1. Clonar el repositorio o descargarlo:
   ```bash
   git clone https://github.com/usuario/repositorio.git
   cd repositorio
Instalar las dependencias necesarias:

Ejecutar el script:

python cart_experiments.py
Resultados esperados

Al ejecutar el script se obtendrán:

Un archivo results_cart_runs.csv con los resultados de cada ejecución:

Accuracy

F1-score

Z-score del F1

Parámetros usados (test_size, max_depth, min_samples_split)

Una gráfica metrics_plot.png que muestra:

Accuracy y F1 en escala 0–1.

Z-score del F1 en eje derecho.

Resumen estadístico en consola con:

Media y desviación estándar del F1.

Descripción general de las métricas.

 Autores

Yohan Contreras

Johan Sierra

 Notas

El script realiza 50 ejecuciones automáticas, variando parámetros del árbol de decisión y el tamaño del conjunto de prueba.

El modelo utilizado es un DecisionTreeClassifier de scikit-learn con criterio Gini.
pip install pandas numpy matplotlib seaborn scikit-learn
