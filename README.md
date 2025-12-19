# 🔫 CS:GO Enemy Detection - Mapa Nuke (YOLOv8)

Este repositorio contiene la implementación de un modelo de Deep Learning basado en **YOLOv8** para la detección y clasificación de personajes en el videojuego *Counter-Strike: Global Offensive*. El proyecto está acotado específicamente al mapa **Nuke**, utilizando las skins *default* para ambos bandos.

## 📝 Descripción del Proyecto
El objetivo principal es identificar y diferenciar en tiempo real a los **Antiterroristas (CT)** de los **Terroristas (TT)**. El modelo aborda desafíos críticos de visión por computadora como la oclusión parcial, la velocidad de movimiento y el camuflaje visual generado por las texturas industriales y tonos azulados/grises del mapa Nuke.

## 📊 Metodología y Dataset
* **Fuente:** Capturas de pantalla in-game procesadas.
* **Etiquetado:** Realizado colaborativamente mediante la herramienta **Roboflow**.
* **Distribución de Datos:**
    * **Entrenamiento (Train):** 849 imágenes (70%).
    * **Validación (Val):** 243 imágenes (20%).
    * **Prueba (Test):** 122 imágenes (10%).
* **Entorno de Experimentación:** Google Colab utilizando una **GPU NVIDIA T4**.

## ⚙️ Configuración del Modelo
[cite_start]Se utilizó la arquitectura **YOLOv8** con los siguientes hiperparámetros clave[cite: 3]:
* **Épocas:** 20.
* **Tamaño de imagen:** 640x640 píxeles.
* **Batch Size:** 16 (default).
* **Augmentation (20%):** Mosaic, Scaling y Translation para mejorar la robustez frente a diferentes ángulos de visión.

## 📈 Resultados y Métricas
Tras el entrenamiento, el modelo alcanzó un desempeño sobresaliente en el set de validación:

| Métrica | Valor Global (All) | Antiterrorista CT | Terrorista TT |
| :--- | :---: | :---: | :---: |
| **mAP@50** | **0.917** | 0.893 | 0.941 |
| **Precision (P)** | **0.910** | 0.890 | 0.930 |
| **Recall (R)** | **0.867** | 0.826 | 0.908 |

### Análisis Crítico
1. **Confusión Zero:** La matriz de confusión revela que existe un **0% de error cruzado** entre facciones; el modelo nunca confunde un CT con un TT.
2. **Efecto Contraste:** Se observa que la detección de Terroristas (TT) es ligeramente superior debido a que sus colores (marrón/beige) contrastan más con el entorno gris de Nuke en comparación con el azul oscuro de los CT.
3. **Punto Óptimo:** El equilibrio máximo de rendimiento (**F1-Score de 0.89**) se logra con un umbral de confianza de **0.422**.

## 📂 Estructura del Repositorio
* `/models`: Archivo `best.pt` con los pesos finales del entrenamiento.
* `/notebooks`: Notebook de Google Colab con el proceso de entrenamiento e inferencia.
* `/results`: Imágenes y videos de prueba procesados frame a frame.

## 🚀 Uso e Inferencia
Para probar el modelo localmente:
1. Instalar dependencias: `pip install ultralytics opencv-python`.
2. Ejecutar inferencia:
```python
from ultralytics import YOLO
model = YOLO('models/best.pt')
results = model.predict(source='video_o_imagen.mp4', save=True, conf=0.422)

```

## 👥 Autores

Proyecto desarrollado para el **Taller de Introducción a Visión por Computadora** por estudiantes de Ingeniería Informática de la Universidad del Bío-Bío:

* **Bastian Arriagada Quero**

* **Diego Vargas Gomez** 

