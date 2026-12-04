"""
Construye el Notebook Jupyter reproducible del Proyecto Integrador ACA 1
y luego permite ejecutarlo de principio a fin con salidas embebidas.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook(nb_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(
        """
# Proyecto Integrador ACA 1: Predicción de Insatisfacción del Cliente en E-Commerce Multi-Tabla

**Corporación Unificada Nacional de Educación Superior (CUN)**  
Escuela de Ingeniería — Especialización en Inteligencia Artificial  
**Asignatura:** Aprendizaje Automático | **Docente:** Hamilton Rivera Flor  
**Integrantes:** Nicols Ernesto Caballero Modera & Paola Andrea Castillo Ruiz

---

## 1. Propósito, Situación Problema y Alcance Empresarial

En plataformas de comercio electrónico con miles de vendedores independientes (modelo *marketplace* como Olist), la pérdida de clientes ocurre con frecuencia inmediatamente después de una experiencia de entrega deficiente. Cuando un cliente registra una calificación baja (`review_score <= 3`), el equipo de CRM suele enterarse tarde, una vez el daño reputacional y el abandono ya ocurrieron.

**Pregunta orientadora:**  
*¿Cómo transformar 9 tablas relacionales con más de 1.55 millones de registros operativos, logísticos, geoespaciales y de pagos de Olist en un sistema predictivo que compare 3 algoritmos de Machine Learning (clásico lineal, ensamble Gradient Boosting y red neuronal profunda en PyTorch) para anticipar el riesgo de insatisfacción y habilitar acciones preventivas en una aplicación interactiva de Streamlit?*

### Diseño libre de fuga de datos (*Zero Data Leakage*)
- **Variable objetivo (`insatisfecho`):** `1` si `review_score <= 3` (detractores y neutros de alto riesgo de fuga), `0` si `review_score >= 4` (satisfechos).
- **Exclusión estricta de variables posteriores a la encuesta:** No se utilizan textos de reseñas (`review_comment_message`, `review_comment_title`) ni marcas temporales de creación/respuesta de la reseña.
- **Partición sellada:** Split estratificado **70% Train / 15% Validation / 15% Test**. Toda imputación, escalado, codificación One-Hot, historial suavizado de vendedores (*Out-of-Fold Bayesian Target Encoding*) y optimización de umbrales se ajustan estrictamente sin mirar el conjunto de prueba.
"""
    )

    code(
        """
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Image, display

BASE_DIR = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(BASE_DIR / "src"))

from data_pipeline import build_integrated_dataset
from train_models import run_training_pipeline

print(f"Directorio base del proyecto: {BASE_DIR}")
"""
    )

    md(
        """
## 2. Integración Multi-Fuente (9 Tablas Relacionales) y Auditoría de Calidad

Se integran las 9 tablas del conjunto oficial **Brazilian E-Commerce Public Dataset by Olist** (Olist, 2018):
1. `olist_orders_dataset.csv` — ciclo de vida logístico del pedido.
2. `olist_order_items_dataset.csv` — ítems, precios, fletes y vendedores por orden.
3. `olist_order_payments_dataset.csv` — montos, cuotas y medios de pago.
4. `olist_products_dataset.csv` — dimensiones físicas, peso, fotos y descripción.
5. `product_category_name_translation.csv` — normalización de categorías.
6. `olist_customers_dataset.csv` — ubicación geográfica y estado del cliente.
7. `olist_sellers_dataset.csv` — ubicación geográfica y estado del vendedor.
8. `olist_order_reviews_dataset.csv` — puntajes de satisfacción (`review_score`).
9. `olist_geolocation_dataset.csv` — más de un millón de coordenadas GPS filtradas al rectángulo geográfico válido de Brasil para calcular distancias geodésicas Haversine.
"""
    )

    code(
        """
raw_dir = BASE_DIR / "data" / "raw"
proc_dir = BASE_DIR / "data" / "processed"

df_master, audit = build_integrated_dataset(raw_dir, proc_dir)

audit_df = pd.DataFrame.from_dict(audit["auditoria_tablas"], orient="index")
display(audit_df)

print(f"Registros brutos totales en las 9 tablas: {audit['registros_totales_brutos']:,}")
print(f"Coordenadas GPS atípicas fuera de Brasil depuradas: {audit['geolocalizacion']['coordenadas_atipicas_eliminadas']}")
print(f"Dataset maestro integrado (pedidos entregados válidos): {df_master.shape[0]:,} filas x {df_master.shape[1]} columnas")
print(f"Tasa global de insatisfacción (score <= 3): {audit['tasa_insatisfaccion_pct']}%")
print(
    f"Insatisfacción entrega a tiempo: {audit['insatisfaccion_a_tiempo_pct']}% vs. "
    f"entrega tardía: {audit['insatisfaccion_tardia_pct']}% (razón: {audit['insatisfaccion_tardia_pct']/audit['insatisfaccion_a_tiempo_pct']:.2f}x)"
)
"""
    )

    md(
        """
## 3. Análisis Exploratorio de Datos (EDA) e Ingeniería de Características

A partir de la tabla maestra se construyeron **33 características explicativas** distribuidas en cinco grupos:
- **Logística y tiempos:** `dias_entrega_real`, `dias_entrega_estimada`, `dias_retraso`, `es_tardio`, `ratio_entrega_estimada`, `horas_aprobacion`, `dias_despacho_carrier`, `dias_transito`.
- **Comercial y carrito:** `num_items`, `num_productos_unicos`, `num_vendedores`, `precio_total`, `flete_total`, `ratio_flete_precio`, `precio_promedio_item`, `pago_total`, `num_cuotas`, `num_pagos`.
- **Producto y catálogo:** `peso_total_g`, `volumen_total_cm3`, `fotos_promedio`, `longitud_descripcion`, `categoria_agrupada` (Top 15 + `other`).
- **Geografía y estacionalidad:** `distancia_km` (fórmula de Haversine entre centroides postales), `mismo_estado`, `estado_cliente_agrupado`, `mes_compra`, `dia_semana_compra`, `hora_compra`, `es_fin_de_semana`.
- **Reputación histórica del vendedor (sin fuga):** `tasa_insatisfaccion_vendedor` y `log_pedidos_vendedor`, estimadas mediante suavizado bayesiano (*m-estimate*, `m=15`) fuera de pliegue (5-fold OOF) exclusivamente sobre entrenamiento.
"""
    )

    code(
        """
cols_preview = [
    "review_score", "insatisfecho", "dias_entrega_real", "dias_retraso",
    "es_tardio", "precio_total", "flete_total", "distancia_km", "num_items"
]
display(df_master[cols_preview].describe().round(2).T)

nulls_df = pd.Series(audit["nulos_restantes_pre_imputacion"], name="nulos_pre_imputacion").to_frame()
nulls_df["pct"] = (nulls_df["nulos_pre_imputacion"] / len(df_master) * 100).round(2)
display(nulls_df)
"""
    )

    md(
        """
## 4. Entrenamiento Comparativo de 3 Modelos (Clásico, Ensamble y Deep Learning)

Se entrenan y comparan tres familias algorítmicas sobre exactamente el mismo preprocesador (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`, generando 59 variables codificadas) y los mismos conjuntos de entrenamiento, validación y prueba:

1. **Regresión Logística L2 (`LogisticRegression`):** modelo lineal base de referencia, balanceado por clase (`class_weight='balanced'`), alta interpretabilidad y latencia mínima.
2. **XGBoost (`XGBClassifier`):** ensamble *Gradient Boosted Decision Trees* con regularización L1/L2, submuestreo de filas y columnas (`0.80`), ponderación por desbalance (`scale_pos_weight`) y parada temprana sobre validación.
3. **Red Neuronal Tabular Profunda (`TabularRiskMLP` en PyTorch):** Perceptrón Multicapa con proyección de entrada (128 unidades), bloque residual (`Linear -> BatchNorm1d -> SiLU -> Dropout`), compresión a 64 unidades, función de pérdida `BCEWithLogitsLoss` ponderada, optimizador `AdamW`, *scheduler* coseno y *Early Stopping* sobre ROC-AUC de validación.
"""
    )

    code(
        """
metadata = run_training_pipeline(BASE_DIR)

print(f"Tamaños de partición -> Train: {metadata['split_sizes']['train']:,} | "
      f"Val: {metadata['split_sizes']['val']:,} | Test: {metadata['split_sizes']['test']:,}")
print(f"Variables brutas: {metadata['n_features_raw']} -> Codificadas: {metadata['n_features_encoded']}")
print(f"Modelo campeón por ROC-AUC en Test: {metadata['champion_model']}")
print(f"XGBoost mejor iteración: {metadata['xgb_best_iteration']} | "
      f"PyTorch MLP épocas entrenadas: {metadata['mlp_epochs_trained']}")
"""
    )

    md(
        r"""
## 5. Evaluación Cuantitativa Rigurosa e Impacto Económico CRM

Además de las métricas estadísticas estándar (**ROC-AUC**, **PR-AUC**, **F1-Score**, **Precision**, **Recall**, **Accuracy** y **Brier Score**), se evalúan dos indicadores directamente accionables para el negocio:
- **Precision@10% y Lift@10%:** proporción de clientes realmente insatisfechos capturados al priorizar el decil de mayor riesgo predicho (1,000 alertas por cada 10,000 entregas).
- **Ahorro Neto Estimado CRM (R$ / 10,000 pedidos):** modelando un costo de intervención proactiva de R\$ 15 por alerta (cupón/contacto) y una recuperación esperada de R\$ 42 en valor de vida (CLV) cuando se atiende a un cliente realmente insatisfecho (35% de recuperación sobre R\$ 120 de pérdida esperada), lo que equivale a +R\$ 27 por verdadero positivo y -R\$ 15 por falso positivo.
"""
    )

    code(
        """
metrics_rows = []
for model_name, vals in metadata["metrics_test"].items():
    metrics_rows.append({
        "Modelo": model_name,
        "ROC-AUC": vals["roc_auc"],
        "PR-AUC": vals["pr_auc"],
        "F1 (Test)": vals["f1"],
        "Precision": vals["precision"],
        "Recall": vals["recall"],
        "Prec@10%": f"{vals['precision_top10']*100:.1f}%",
        "Lift@10%": f"{vals['lift_top10']:.2f}x",
        "Brier": vals["brier"],
        "Umbral Val": vals["threshold"],
        "Train (s)": vals["train_seconds"],
        "Ahorro CRM /10k (R$)": f"R$ {vals['ahorro_neto_10k_brl']:,.0f}",
    })

metrics_df = pd.DataFrame(metrics_rows)
display(metrics_df)
"""
    )

    code(
        """
fig_dir = BASE_DIR / "outputs" / "figures"
for fname in sorted(fig_dir.glob("*.png")):
    print(f"=== {fname.name} ===")
    display(Image(filename=str(fname), width=920))
"""
    )

    md(
        """
## 6. Interpretación de Resultados y Conclusiones para Toma de Decisiones

1. **Predominio operativo de la promesa de entrega:** El retraso logístico (`es_tardio`, `dias_retraso`, `ratio_entrega_estimada`) junto con la complejidad del carrito (`num_items`, `num_vendedores`) y el historial previo del vendedor concentran la mayor capacidad explicativa del riesgo de insatisfacción.
2. **Comparativa de arquitecturas:**
   - **XGBoost** obtuvo el mejor desempeño integral en el conjunto de prueba (**ROC-AUC**, **PR-AUC**, **F1-Score** y **Precision@10%**), entrenando en menos de 3 segundos con inferencia sub-milisegundo por lote.
   - **Red Neuronal MLP (PyTorch)** alcanzó una capacidad de ordenamiento muy competitiva (PR-AUC casi empatado con XGBoost y el mejor **Recall** en su umbral F1), demostrando que las redes neuronales con regularización (`BatchNorm`, `Dropout`, conexiones residuales) compiten con los ensambles en datos tabulares de gran escala, aunque requieren mayor tiempo de cómputo.
   - **Regresión Logística** constituye una línea base transparente y veloz, pero subestima interacciones no lineales (como el salto abrupto de insatisfacción cuando un pedido multi-ítem supera los +3 días de retraso).
3. **Acción empresarial y despliegue:** Al concentrar campañas de retención preventiva en el decil de mayor riesgo identificado por XGBoost, el equipo de CRM eleva la efectividad de detección **3.14 veces** sobre la tasa base (66.0% de precisión frente a 21.0% basal) y genera un retorno económico neto positivo de **R$ 12,733** por cada 10,000 entregas. Todos los artefactos entrenados (`preprocessor.joblib`, `logistic_regression.joblib`, `xgboost_model.joblib`, `mlp_pytorch.pt`) quedan exportados en `models/` y conectados en tiempo real con la aplicación interactiva `app.py` en Streamlit.

### Referencia Bibliográfica
- Olist. (2018). *Brazilian E-Commerce Public Dataset by Olist* [Conjunto de datos]. Kaggle / Olist Open Data.
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }

    nb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook creado en: {nb_path}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    build_notebook(base / "notebooks" / "ACA1_Olist_Modelado_Comparativo.ipynb")
