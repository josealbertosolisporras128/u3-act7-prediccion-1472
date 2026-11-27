print("jose solis nc 1472")

# =====================================================
# EJEMPLO 1: Predicción de PÍXELES TOTALES a partir de CARAS DETECTADAS
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 imágenes)
# Número de caras detectadas en cada imagen (entre 1 y 15)
np.random.seed(42)  # Para que los resultados sean siempre iguales
caras = np.random.randint(1, 16, 20)

# Píxeles totales generados con una fórmula + ruido realista
# Ejemplo: imágenes de mayor resolución suelen capturar grupos más grandes
# Fórmula base: pixeles ≈ 500,000 + 250,000 * caras
pixeles = 500000 + 250000 * caras + np.random.normal(0, 80000, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Caras_Detectadas': caras,
    'Pixeles_Totales': pixeles
})

print("\n📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (número de caras), y = salida (píxeles totales)
X = datos[['Caras_Detectadas']]   # debe ser matriz (con doble corchete)
y = datos['Pixeles_Totales']       # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Píxeles = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Caras")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevas_caras = np.array([[8]])  # imagen con 8 caras detectadas
pixeles_predichos = modelo.predict(nuevas_caras)
print(f"\n🖼️ Para una imagen con 8 caras detectadas, los píxeles totales predichos son: {pixeles_predichos[0]:,.0f} px")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Caras_Detectadas'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Caras_Detectadas'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(1, 15, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(8, pixeles_predichos, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción (8 caras)')

plt.title('🖼️ Predicción de Píxeles Totales a partir de Caras Detectadas', fontsize=14, fontweight='bold')
plt.xlabel('Número de caras detectadas')
plt.ylabel('Píxeles totales de la imagen')
plt.legend()
plt.tight_layout()
plt.show()

print("jose solis nc 1472")