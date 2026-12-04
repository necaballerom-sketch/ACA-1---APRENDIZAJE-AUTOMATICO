# Proyecto Integrador ACA 1 — Aprendizaje Automático y Redes Neuronales

**Corporación Unificada Nacional de Educación Superior (CUN)**  
Escuela de Ingeniería | Especialización en Inteligencia Artificial  
**Asignatura:** Aprendizaje Automático | **Docente:** Hamilton Rivera Flor  
**Integrantes:** Nicols Ernesto Caballero Modera & Paola Andrea Castillo Ruiz

## Enlaces del Proyecto
- **Aplicación Interactiva (Streamlit Cloud):** https://aca-1---aprendizaje-automatico-bxjyg7pwfjd3bmtqnmtgxf.streamlit.app/
- **Video de Sustentación (YouTube):** https://www.youtube.com/watch?v=cWh9X6aQTgA
- **Repositorio GitHub:** https://github.com/necaballerom-sketch/ACA-1---APRENDIZAJE-AUTOMATICO

## Descripción del Proyecto
Solución integral de Machine Learning sobre el conjunto relacional **Brazilian E-Commerce Public Dataset by Olist** (9 tablas, 1,550,922 registros brutos, 95,824 pedidos entregados válidos) orientada a predecir el riesgo de insatisfacción del cliente (`review_score <= 3`) al finalizar la entrega y habilitar acciones preventivas de retención CRM.

Se entrenan y evalúan comparativamente tres familias de algoritmos sobre un pipeline sin fuga de datos (*Zero Data Leakage*, split estratificado 70/15/15 y codificación bayesiana fuera de pliegue del historial del vendedor):
1. **Regresión Logística (L2, balanceada):** modelo lineal base de referencia (`ROC-AUC: 0.7080`, `PR-AUC: 0.4821`).
2. **XGBoost Classifier (Ensamble GBDT — Modelo Campeón):** mejor desempeño integral (`ROC-AUC: 0.7140`, `PR-AUC: 0.5074`, `F1: 0.4562`, `Precision@10%: 66.0%`, `Lift: 3.14x`, ahorro neto estimado `R$ 12,733 / 10,000 pedidos`).
3. **Red Neuronal Tabular Profunda (`TabularRiskMLP` en PyTorch):** Perceptrón Multicapa con bloque residual, `BatchNorm1d`, `SiLU`, `Dropout`, `AdamW` y *Early Stopping* (`ROC-AUC: 0.7110`, `PR-AUC: 0.5032`, mayor Recall con `0.5233`).

## Estructura del Repositorio
```text
proyecto_aca1/
├── app.py                                      # Aplicación interactiva Streamlit
├── requirements.txt                            # Dependencias para despliegue en Streamlit Cloud
├── .streamlit/config.toml                      # Tema visual de Streamlit
├── src/
│   ├── data_pipeline.py                        # Integración multi-tabla (9 CSVs) y feature engineering
│   ├── mlp_model.py                            # Arquitectura PyTorch TabularRiskMLP
│   ├── train_models.py                         # Entrenamiento comparativo, métricas y gráficos
│   └── build_notebook.py                       # Generador reproducible del notebook
├── notebooks/
│   └── ACA1_Olist_Modelado_Comparativo.ipynb   # Notebook ejecutado con resultados embebidos
├── models/                                     # Artefactos entrenados listos para inferencia
├── data/processed/data_audit.json              # Auditoría de calidad de las 9 tablas
├── outputs/figures/                            # Gráficos de evaluación (300 DPI)
└── poster/                                     # Generador del Póster Infográfico PDF y actualizador de enlaces
```

## Ejecución Local
```bash
pip install -r requirements.txt
streamlit run app.py
```
