# Hábitos digitales y bienestar

Predice el índice de felicidad (escala 1–10) a partir de hábitos digitales y variables de bienestar. Trabajo final de la asignatura Aprendizaje Automático II del Grado en Ciencia de Datos e IA (curso 2025–2026). El análisis exploratorio y el primer modelo con Random Forest son individuales; la comparación de modelos y la optimización de Gradient Boosting se hicieron en pareja.

## Datos

*Mental Health and Social Media Balance Dataset*: 500 filas y 10 columnas con edad, género, tiempo de pantalla, calidad del sueño, estrés, días sin redes, ejercicio, plataforma e índice de felicidad. El CSV no se incluye porque no hay una licencia de redistribución verificada.

## Qué contiene

- **Análisis exploratorio** (notebook): distribuciones, correlaciones, comparación por plataforma, género y edad, ANOVA y Random Forest inicial.
- **Primera fase** (script): preparación de datos, figuras y Random Forest de 200 árboles con partición 80/20 y semilla 42.
- **Versión final** (script): Random Forest frente a Gradient Boosting, variables categóricas con `ColumnTransformer` y `OneHotEncoder`, y `GridSearchCV` con 192 combinaciones, cinco particiones y métrica R².
- **Figuras**: seis gráficos del análisis exploratorio.

## Resultados

| Modelo | RMSE | R² |
| --- | --- | --- |
| Random Forest | 0.936 | 0.631 |
| Gradient Boosting básico | 0.929 | 0.637 |
| Gradient Boosting optimizado | **0.903** | **0.656** |

Mejor configuración: `learning_rate=0.01`, `max_depth=2`, `n_estimators=300`, `subsample=0.8`. El estrés (−0.737), el tiempo de pantalla (−0.705) y el sueño (+0.679) son las variables más asociadas con la felicidad.

![Distribuciones de las variables numéricas](figures/01_distribuciones_numericas.png)

## Limitaciones

Las correlaciones son de Pearson; con estas variables habría sido más adecuado Spearman. Las métricas corresponden a una única partición de prueba, sin intervalos de incertidumbre. Las asociaciones encontradas son dentro de la muestra, no relaciones causales.
