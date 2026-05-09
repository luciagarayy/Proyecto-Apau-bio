# Proyecto 1 APBIO Lucía Garay Jaime

Sistema híbrido bioinspirado con aprendizaje por refuerzo para `MountainCar-v0`.

En este proyecto se implementa un agente DQN combinado con el componente inspirado en el algoritmo de selección negativa NSA. La idea es usar el módulo bioinspirado para detectar estados novedosos durante el entrenamiento y añadir una señal extra que ayude a la exploración.

# Estructura

- dqn.py: implementación del agente DQN
- nsa.py: implementación de NSA
- entrenar.py: ejecuta un entrenamiento individual
- pruebas.py: lanza el conjunto de prueba
- graficas.py: figuras y resúmenes a partir de los csv
- pruebas/: csv de las pruebas
- figures/: figuras generadas

El proyecto se ha ejecutado con Python 3.13 y las dependencias que aparecen en requirements.txt

# Instalación

- Crear y activar un entorno virtual:

python -m venv .venv
.venv\Scripts\activate

- Instalar dependencias:

pip install -r requirements.txt


# Ejecución rápida

- Para comprobar que todo funciona, se puede lanzar una ejecución corta del modelo híbrido y del baseline:

python entrenar.py --mode hybrid --seed 0 --episodes 10 --output pruebas/prueba_hibrida.csv

python entrenar.py --mode baseline --seed 0 --episodes 10 --output pruebas/prueba_base.csv

# Ejecución completa de las pruebas

- Las pruebas principales se ejecutan con (tarda unas 2 horas):

python pruebas.py --episodes 300

Este script genera (pruebas.py):

- 5 semillas del sistema híbrido (5 csv)
- 5 semillas de baseline (5 csv)
- Un barrido de learning_rate (15 csv)
- Un barrido de novelty_radius(15 csv)
- Un barrido de max_self_size (15 csv)

Deben aparecer 55 archivos .csv
Los resultados se guardan en la carpeta pruebas/.

# Generación de figuras

Una vez ejecutado prueba.py, ejecutamos:

python graficas.py

Este script genera (graficas.py):

- curva de aprendizaje
- diagnósticos del componente NSA
- barridos de hiperparámetros
- resumen de métricas
- eficiencia muestral

Los resultados se guardan en la carpeta figures/.

# Resumen del enfoque

El sistema híbrido utiliza:

- DQN como algoritmo de aprendizaje por refuerzo para un entorno con acciones discretas.
- NSA como componente bioinspirado para detectar novedad en el espacio de estados.

El módulo NSA participa en el entrenamiento:

- Añade un bonus de novedad a la recompensa.
- Ajusta la exploración del agente cuando detecta estados poco frecuentes.

La comparación principal del proyecto es entre:

- DQN + NSA (modelo híbrido),
- DQN solo (baseline).
