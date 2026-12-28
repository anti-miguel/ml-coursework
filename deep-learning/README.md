# Perceptrón, Adaline y neurona sigmoide

Comparación del aprendizaje de las compuertas lógicas AND, OR y XOR usando tres modelos de una sola neurona: Perceptrón, Adaline y neurona sigmoide. Las cuatro entradas binarias y sus etiquetas se definen directamente en los cuadernos, sin necesidad de datos externos.

## Modelos y método

- **Perceptrón**: actualiza los pesos ejemplo a ejemplo. Se entrena hasta 50 épocas.
- **Adaline**: descenso de gradiente por lotes con umbral de 0.5. Se ejecuta con 100 épocas en la entrega y 400 épocas en la versión extendida.
- **Neurona sigmoide**: compara dos funciones de coste, error cuadrático medio (MSE) y entropía cruzada (CE), durante 500 épocas.

Se conservan seis figuras por cuaderno con la evolución del aprendizaje.

## Resultados

### Perceptrón

| Compuerta | Épocas hasta clasificar las 4 entradas |
|-----------|---------------------------------------|
| AND       | 4                                     |
| OR        | 4                                     |
| XOR       | No resuelve en 50 épocas              |

### Adaline (400 épocas)

| Compuerta | Primera época con las 4 clasificaciones correctas | Coste final |
|-----------|--------------------------------------------------|-------------|
| AND       | 192                                              | 0.042306    |
| OR        | 65                                               | 0.034506    |
| XOR       | No clasifica correctamente las 4 entradas        | 0.127314    |

### Neurona sigmoide (500 épocas)

| Compuerta | Épocas (CE) | Épocas (MSE) | Coste final CE | Coste final MSE |
|-----------|-------------|--------------|----------------|-----------------|
| AND       | 34          | 109          | —              | —               |
| OR        | 40          | 121          | —              | —               |
| XOR       | No resuelve | No resuelve  | 0.693147       | 0.125           |

En XOR con sigmoide, las salidas se quedan en 0.5 con la inicialización utilizada. Las escalas de MSE y CE son diferentes, por lo que los costes no son comparables entre sí.

## Limitaciones

- XOR no es linealmente separable, por lo que ninguno de los tres modelos de una sola neurona lo resuelve.
- Los resultados de Adaline con 400 épocas no corresponden a la ejecución de 100 épocas de la entrega principal.
