PROYECTO: CLASIFICACIÓN DE COMIDAS TÍPICAS CHILENAS (DEEP LEARNING)
==================================================================

Este proyecto implementa y evalúa un modelo de Clasificación de Imágenes utilizando PyTorch para identificar comidas típicas chilenas a partir de fotografías. Utilizamos la técnica de Transfer Learning con arquitecturas pre-entrenadas (EfficientNet o ResNet) para lograr una alta exactitud.

El objetivo principal es la reproducibilidad y la portabilidad del modelo entrenado.


1. CONFIGURACIÓN DEL ENTORNO Y REQUISITOS
----------------------------------------

### Requisitos de Hardware

Para el entrenamiento eficiente (Bloques 5 y 6), se requiere una GPU NVIDIA con soporte CUDA (Versión 12.1 en este entorno de trabajo).

### Instalación de Dependencias

Es fundamental usar un entorno virtual estable (ej. 'venv_stable_312' con Python 3.12). Con el entorno ACTIVO, ejecute los siguientes comandos:

1. PyTorch y CUDA:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

2. Utilidades:
pip install numpy matplotlib tqdm scikit-learn pillow opencv-python==4.9.0.80


2. ESTRUCTURA DE ARCHIVOS Y RUTAS
---------------------------------

El notebook asume una estructura de dataset en carpetas (ImageFolder) y utiliza rutas RELATIVAS para la portabilidad.

El archivo clave generado es **_runs/best_model.pt**.


3. CONFIGURACIÓN Y PARÁMETROS CLAVE (BLOQUE 1)
---------------------------------------------

Ajuste estos parámetros al inicio del notebook para controlar el entrenamiento:

* **ARCH:** "efficientnet_b0" o "resnet50".
* **EPOCHS:** Máximo de épocas para entrenar.
* **PATIENCE:** Criterio para el Early Stopping.
* **UNFREEZE:** True/False para activar la Fase 2 (Fine-Tuning).
* **USE_CLASS_WEIGHTS:** True para usar ponderación y mitigar el desbalance.


4. FLUJO DE EJECUCIÓN DEL PROYECTO
---------------------------------

El notebook está dividido en bloques y debe ejecutarse secuencialmente:

| Bloque | Función Principal | Propósito |
| :--- | :--- | :--- |
| **1-4** | Configuración y Funciones | Define el entorno, carga los datos y prepara las funciones de entrenamiento/evaluación. |
| **5** | Fase 1: Transfer Learning | Entrena la capa de clasificación (cabeza). **Guarda el mejor checkpoint (best_model.pt).** |
| **6** | Fase 2: Fine-Tuning | Descongela la base del modelo y afina los pesos para mayor rendimiento. **Actualiza best_model.pt.** |
| **7** | Evaluación Final | Carga el **best_model.pt** y genera el Reporte de Clasificación (Precision, F1-Score) y la Matriz de Confusión en el set de prueba. |
| **8** | Inferencia Rápida | Carga el modelo guardado para hacer predicciones inmediatas en nuevas imágenes. |


5. PORTABILIDAD Y CHECKPOINTING
-------------------------------

El modelo entrenado se guarda como un checkpoint (.pt) que contiene los pesos, la arquitectura y los nombres de las clases.

* **Archivo Clave:** `Dataset-Comida-Chilena_imagefolder/_runs/best_model.pt`

Para mover el proyecto a otro computador, simplemente copie la carpeta **Dataset-Comida-Chilena_imagefolder** completa (incluyendo la subcarpeta **_runs/**) y el notebook. Al ejecutar el Bloque 8 en el nuevo PC, el modelo se cargará instantáneamente, sin necesidad de reentrenar.