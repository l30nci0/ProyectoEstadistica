# Estimación de Esfuerzo de Software

Análisis de la relación entre tamaño funcional NESMA y esfuerzo de desarrollo mediante técnicas de modelado predictivo y evaluación estadística.

## Estructura

```
ProyectoEsta/
├── data/429.csv, 45.csv
├── notebooks/proyecto_final.ipynb
├── outputs/figures/    # Gráficos generados
├── outputs/tables/     # Tablas CSV
├── src/analisis.py
└── requirements.txt
```

## Uso

```bash
pip install -r requirements.txt
python src/analisis.py
jupyter notebook notebooks/proyecto_final.ipynb
```

## Fases

| Fase | Contenido |
|------|-----------|
| I | AED: estadísticos, histogramas, boxplots, scatter, correlación |
| II | Regresión lineal, R², residuos |
| III | Normalidad, ANOVA / Wilcoxon |
| IV | Análisis crítico de errores |
| V | Conclusiones |
