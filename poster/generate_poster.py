"""
Generador del Póster Infográfico Académico en PDF (Formato A2 Vertical - 1 Página)
para el Proyecto Integrador ACA 1 (CUN - Especialización en Inteligencia Artificial).

Uso por defecto (con enlaces editables de marcador):
    python poster/generate_poster.py

Uso para actualizar enlaces públicos finales antes de subir a Cdigital:
    python poster/generate_poster.py ^
        --repo "https://github.com/usuario/aca1-olist-ml" ^
        --app "https://aca1-olist-ml.streamlit.app" ^
        --video "https://youtu.be/XXXXXXXXXXX"
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import qrcode
from playwright.sync_api import sync_playwright


def img_to_data_uri(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_qr_data_uri(url: str, fill_color: str = "#0F172A") -> str:
    qr = qrcode.QRCode(version=1, box_size=5, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color=fill_color, back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_poster_html(
    base_dir: Path,
    repo_url: str,
    app_url: str,
    video_url: str,
) -> str:
    with open(base_dir / "models" / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(base_dir / "data" / "processed" / "data_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)

    fig_dir = base_dir / "outputs" / "figures"
    shot_dir = base_dir / "outputs" / "screenshots"

    img_eda = img_to_data_uri(fig_dir / "01_eda_insatisfaccion_logistica.png")
    img_roc = img_to_data_uri(fig_dir / "02_roc_pr_comparativa.png")
    img_cm = img_to_data_uri(fig_dir / "03_matrices_confusion.png")
    img_mlp = img_to_data_uri(fig_dir / "04_pytorch_mlp_curvas.png")
    img_imp = img_to_data_uri(fig_dir / "05_importancia_e_impacto_negocio.png")
    img_st1 = img_to_data_uri(shot_dir / "streamlit_simulador_alto_riesgo.png")
    img_st2 = img_to_data_uri(shot_dir / "streamlit_comparativa.png")

    qr_repo = make_qr_data_uri(repo_url, "#0F172A")
    qr_app = make_qr_data_uri(app_url, "#0F766E")
    qr_video = make_qr_data_uri(video_url, "#B91C1C")

    m = meta["metrics_test"]
    lr = m["Regresión Logística"]
    xgb = m["XGBoost"]
    mlp = m["Red Neuronal MLP (PyTorch)"]

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<title>Póster Infográfico ACA 1 — Aprendizaje Automático (CUN)</title>
<style>
  @page {{
    size: 420mm auto;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    width: 420mm;
    min-height: 594mm;
    font-family: 'Segoe UI', 'Inter', Arial, sans-serif;
    background: #F1F5F9;
    color: #0F172A;
    display: flex;
    flex-direction: column;
  }}

  /* HEADER */
  .header {{
    background: linear-gradient(125deg, #0B132B 0%, #162447 52%, #0F766E 100%);
    color: #FFFFFF;
    padding: 13mm 16mm 11mm 16mm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 3mm solid #14B8A6;
  }}
  .header-left {{
    width: 71%;
  }}
  .inst-tag {{
    display: inline-block;
    font-size: 9.5pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-weight: 700;
    color: #99F6E4;
    margin-bottom: 3.5mm;
  }}
  .header h1 {{
    font-size: 25.5pt;
    line-height: 1.12;
    font-weight: 800;
    margin-bottom: 3.5mm;
    color: #FFFFFF;
  }}
  .header .subtitle {{
    font-size: 11.8pt;
    color: #E2E8F0;
    line-height: 1.35;
  }}
  .header-right {{
    width: 26.5%;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-radius: 4mm;
    padding: 5mm 6mm;
    font-size: 9.8pt;
    line-height: 1.48;
  }}
  .header-right .meta-title {{
    font-size: 8.5pt;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #99F6E4;
    font-weight: 700;
    margin-bottom: 1.5mm;
  }}
  .header-right strong {{
    color: #FFFFFF;
  }}

  /* KPI RIBBON */
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 5mm;
    padding: 6mm 14mm 0 14mm;
  }}
  .kpi-box {{
    background: #FFFFFF;
    border-radius: 3.5mm;
    padding: 4.2mm 5mm;
    border-top: 1.5mm solid #0F766E;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    text-align: center;
  }}
  .kpi-box.blue {{ border-top-color: #2563EB; }}
  .kpi-box.amber {{ border-top-color: #D97706; }}
  .kpi-box.navy {{ border-top-color: #1E293B; }}
  .kpi-val {{
    font-size: 18pt;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.1;
  }}
  .kpi-lbl {{
    font-size: 8.2pt;
    font-weight: 700;
    text-transform: uppercase;
    color: #475569;
    margin-top: 1.5mm;
  }}
  .kpi-sub {{
    font-size: 7.8pt;
    color: #64748B;
    margin-top: 0.8mm;
  }}

  /* MAIN GRID */
  .content {{
    flex: 1;
    padding: 6mm 14mm 7mm 14mm;
    display: flex;
    flex-direction: column;
    gap: 5.5mm;
  }}
  .row-2col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5.5mm;
  }}
  .row-asymm {{
    display: grid;
    grid-template-columns: 1.08fr 0.92fr;
    gap: 5.5mm;
  }}
  .row-3col {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 5mm;
  }}

  .card {{
    background: #FFFFFF;
    border-radius: 4mm;
    padding: 5.5mm 6.5mm;
    border: 0.35mm solid #CBD5E1;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    display: flex;
    flex-direction: column;
  }}
  .card-title {{
    display: flex;
    align-items: center;
    gap: 2.5mm;
    font-size: 12pt;
    font-weight: 800;
    color: #0F172A;
    padding-bottom: 2.5mm;
    margin-bottom: 3.5mm;
    border-bottom: 0.6mm solid #E2E8F0;
  }}
  .sec-num {{
    background: #0F766E;
    color: #FFFFFF;
    font-size: 8.8pt;
    font-weight: 800;
    padding: 1mm 2.5mm;
    border-radius: 2mm;
  }}
  .sec-num.blue {{ background: #2563EB; }}
  .sec-num.navy {{ background: #1E293B; }}

  p, li {{
    font-size: 9.2pt;
    line-height: 1.42;
    color: #334155;
  }}
  ul {{
    padding-left: 4.5mm;
  }}
  li {{
    margin-bottom: 1.5mm;
  }}

  /* PIPELINE FLOWCHART */
  .flow-wrap {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 3.5mm;
    margin-top: 1mm;
  }}
  .flow-step {{
    background: #F8FAFC;
    border: 0.4mm solid #CBD5E1;
    border-top: 1.4mm solid #0F766E;
    border-radius: 3mm;
    padding: 3.2mm 3.8mm;
    position: relative;
  }}
  .flow-step.s2 {{ border-top-color: #0284C7; }}
  .flow-step.s3 {{ border-top-color: #2563EB; }}
  .flow-step.s4 {{ border-top-color: #7C3AED; }}
  .flow-step.s5 {{ border-top-color: #059669; }}
  .flow-step .step-k {{
    font-size: 7.5pt;
    font-weight: 800;
    text-transform: uppercase;
    color: #0F766E;
  }}
  .flow-step h4 {{
    font-size: 9.4pt;
    font-weight: 800;
    color: #0F172A;
    margin: 0.8mm 0 1.2mm 0;
  }}
  .flow-step p {{
    font-size: 8.1pt;
    line-height: 1.32;
    color: #475569;
  }}

  /* DATA ARCHITECTURE PILLS */
  .schema-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 2.5mm;
    margin: 2mm 0 3mm 0;
  }}
  .tbl-pill {{
    background: #F8FAFC;
    border: 0.35mm solid #CBD5E1;
    border-left: 1.2mm solid #0284C7;
    border-radius: 2.2mm;
    padding: 2mm 2.8mm;
  }}
  .tbl-pill .tname {{
    font-size: 8pt;
    font-weight: 800;
    color: #0F172A;
    font-family: Consolas, monospace;
  }}
  .tbl-pill .tmeta {{
    font-size: 7.4pt;
    color: #64748B;
  }}

  /* MODEL CARDS */
  .model-box {{
    background: #F8FAFC;
    border: 0.35mm solid #CBD5E1;
    border-left: 1.6mm solid #64748B;
    border-radius: 2.8mm;
    padding: 3.2mm 4mm;
  }}
  .model-box.xgb {{ border-left-color: #0F766E; background: #F0FDFA; }}
  .model-box.mlp {{ border-left-color: #2563EB; background: #EFF6FF; }}
  .model-box h4 {{
    font-size: 9.8pt;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 1mm;
  }}
  .model-box p {{
    font-size: 8.3pt;
    line-height: 1.35;
  }}

  /* METRICS TABLE */
  table.metrics {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.5pt;
    margin-bottom: 3.5mm;
  }}
  table.metrics th {{
    background: #0F172A;
    color: #FFFFFF;
    padding: 2.4mm 2mm;
    text-align: center;
    font-weight: 700;
  }}
  table.metrics th:first-child {{ text-align: left; padding-left: 3mm; }}
  table.metrics td {{
    padding: 2.2mm 2mm;
    text-align: center;
    border-bottom: 0.3mm solid #E2E8F0;
    color: #1E293B;
  }}
  table.metrics td:first-child {{ text-align: left; padding-left: 3mm; font-weight: 700; }}
  table.metrics tr.champ td {{
    background: #ECFDF5;
    font-weight: 700;
    color: #065F46;
  }}

  /* IMAGES */
  .fig-img {{
    width: 100%;
    border-radius: 2.5mm;
    border: 0.3mm solid #E2E8F0;
    display: block;
  }}
  .fig-cap {{
    font-size: 7.8pt;
    color: #64748B;
    text-align: center;
    margin-top: 1.2mm;
  }}
  .shot-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3.5mm;
    margin-top: 1mm;
  }}
  .shot-frame {{
    border: 0.4mm solid #94A3B8;
    border-radius: 2.5mm;
    overflow: hidden;
    background: #FFFFFF;
  }}
  .shot-bar {{
    background: #1E293B;
    color: #E2E8F0;
    font-size: 7.4pt;
    font-weight: 600;
    padding: 1.2mm 3mm;
  }}
  .shot-frame img {{
    width: 100%;
    display: block;
  }}

  /* LINKS & QR SECTION */
  .links-card {{
    background: linear-gradient(120deg, #0F172A 0%, #1E293B 100%);
    color: #FFFFFF;
    border-radius: 4mm;
    padding: 5.5mm 6.5mm;
    display: grid;
    grid-template-columns: 0.95fr 1fr 1fr 1fr;
    gap: 4.5mm;
    align-items: center;
  }}
  .links-intro h3 {{
    font-size: 12pt;
    font-weight: 800;
    color: #99F6E4;
    margin-bottom: 1.8mm;
  }}
  .links-intro p {{
    font-size: 8.4pt;
    color: #CBD5E1;
    line-height: 1.38;
  }}
  .link-item {{
    background: rgba(255, 255, 255, 0.08);
    border: 0.35mm solid rgba(255, 255, 255, 0.22);
    border-radius: 3mm;
    padding: 3mm 3.5mm;
    display: flex;
    align-items: center;
    gap: 3.2mm;
  }}
  .link-item img.qr {{
    width: 21mm;
    height: 21mm;
    border-radius: 1.8mm;
    background: #FFFFFF;
    padding: 0.8mm;
    flex-shrink: 0;
  }}
  .link-text {{
    overflow: hidden;
  }}
  .link-text .ltitle {{
    font-size: 8.8pt;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 1mm;
  }}
  .link-text a {{
    font-size: 7.5pt;
    color: #5EEAD4;
    word-break: break-all;
    text-decoration: underline;
    display: block;
    line-height: 1.28;
  }}

  /* FOOTER */
  .footer {{
    padding: 0 14mm 5mm 14mm;
    font-size: 7.6pt;
    color: #64748B;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

  <!-- ENCABEZADO INSTITUCIONAL -->
  <header class="header">
    <div class="header-left">
      <div class="inst-tag">Corporación Unificada Nacional de Educación Superior (CUN) · Escuela de Ingeniería · Especialización en Inteligencia Artificial</div>
      <h1>Predicción de Insatisfacción en E-Commerce Multi-Tabla con ML Clásico y Deep Learning</h1>
      <div class="subtitle">Modelado comparativo (Regresión Logística, XGBoost y Red Neuronal MLP en PyTorch) sobre 9 tablas relacionales de Olist (1.55M registros) y despliegue interactivo en Streamlit para retención CRM proactiva.</div>
    </div>
    <div class="header-right">
      <div class="meta-title">Proyecto Integrador — ACA N° 1</div>
      <div><strong>Asignatura:</strong> Aprendizaje Automático</div>
      <div><strong>Docente:</strong> Hamilton Rivera Flor</div>
      <div style="margin-top:2.2mm;"><strong>Integrantes:</strong><br/>
        • Nicols Ernesto Caballero Modera<br/>
        • Paola Andrea Castillo Ruiz
      </div>
    </div>
  </header>

  <!-- CINTA DE INDICADORES CLAVE -->
  <section class="kpi-strip">
    <div class="kpi-box navy">
      <div class="kpi-val">{audit['registros_totales_brutos']:,}</div>
      <div class="kpi-lbl">Registros Integrados</div>
      <div class="kpi-sub">9 tablas CSV oficiales Olist</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-val">{audit['pedidos_dataset_maestro']:,}</div>
      <div class="kpi-lbl">Pedidos Modelados</div>
      <div class="kpi-sub">33 features · 59 codificadas</div>
    </div>
    <div class="kpi-box blue">
      <div class="kpi-val">{xgb['roc_auc']:.4f}</div>
      <div class="kpi-lbl">ROC-AUC Campeón</div>
      <div class="kpi-sub">XGBoost (PR-AUC {xgb['pr_auc']:.4f})</div>
    </div>
    <div class="kpi-box amber">
      <div class="kpi-val">{xgb['precision_top10']*100:.1f}%</div>
      <div class="kpi-lbl">Precision @ Top 10%</div>
      <div class="kpi-sub">Lift {xgb['lift_top10']:.2f}x vs. base 21.0%</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-val">R$ {xgb['ahorro_neto_10k_brl']:,.0f}</div>
      <div class="kpi-lbl">Ahorro CRM / 10k</div>
      <div class="kpi-sub">Política retención proactiva</div>
    </div>
  </section>

  <!-- CUERPO PRINCIPAL -->
  <main class="content">

    <!-- FILA 1: PROBLEMA + OBJETIVO Y FLUJO METODOLÓGICO -->
    <div class="row-asymm">
      <div class="card">
        <div class="card-title"><span class="sec-num">01</span> Situación Problema y Objetivo General</div>
        <p style="margin-bottom:2.4mm;"><strong>Situación Problema:</strong> En el <em>marketplace</em> brasileño Olist, el <strong>21.04%</strong> de los pedidos entregados reciben una calificación deficiente (<code>review_score ≤ 3</code>). Cuando el pedido supera la fecha prometida, la insatisfacción se dispara del <strong>17.19%</strong> al <strong>65.34%</strong> (3.8 veces más). Los equipos de CRM suelen detectar el problema después de publicada la reseña, cuando el cliente ya abandonó la plataforma.</p>
        <p><strong>Objetivo:</strong> Integrar 9 tablas empresariales sin fuga de datos, entrenar y comparar rigurosamente 3 algoritmos predictivos (lineal, ensamble GBDT y red neuronal PyTorch) para estimar el riesgo de insatisfacción al momento de la entrega, y desplegar un simulador interactivo en Streamlit que habilite intervenciones de retención antes de la encuesta.</p>
      </div>

      <div class="card">
        <div class="card-title"><span class="sec-num blue">02</span> Arquitectura de Datos Multi-Tabla (Zero Leakage)</div>
        <div class="schema-grid">
          <div class="tbl-pill"><div class="tname">orders</div><div class="tmeta">99,441 filas · tiempos</div></div>
          <div class="tbl-pill"><div class="tname">order_items</div><div class="tmeta">112,650 filas · precios/flete</div></div>
          <div class="tbl-pill"><div class="tname">order_payments</div><div class="tmeta">103,886 filas · cuotas</div></div>
          <div class="tbl-pill"><div class="tname">products + cat</div><div class="tmeta">32,951 prod · 71 categorías</div></div>
          <div class="tbl-pill"><div class="tname">customers/sellers</div><div class="tmeta">99k clientes · 3,095 vend.</div></div>
          <div class="tbl-pill"><div class="tname">geolocation</div><div class="tmeta">1.0M GPS · 42 outliers dep.</div></div>
        </div>
        <p><strong>Control de fuga de datos:</strong> se excluyeron textos y fechas de <code>order_reviews</code>. El split estratificado <strong>70/15/15</strong> aísla 14,374 pedidos de prueba; la imputación mediana/moda, escalado, One-Hot y la reputación histórica del vendedor (suavizado bayesiano OOF 5-fold, <em>m</em>=15) se ajustan estrictamente en Train.</p>
      </div>
    </div>

    <!-- FILA 2: DIAGRAMA DE FLUJO METODOLÓGICO -->
    <div class="card" style="padding: 4.5mm 6mm;">
      <div class="card-title" style="margin-bottom:2.2mm;"><span class="sec-num navy">03</span> Diagrama de Flujo Metodológico End-to-End</div>
      <div class="flow-wrap">
        <div class="flow-step">
          <div class="step-k">Paso 1 · Ingesta & EDA</div>
          <h4>Integración 9 Tablas</h4>
          <p>Unión relacional a nivel <code>order_id</code>, depuración de 42 GPS fuera de Brasil y análisis de insatisfacción por retraso.</p>
        </div>
        <div class="flow-step s2">
          <div class="step-k">Paso 2 · Preprocesado</div>
          <h4>33 Variables Clave</h4>
          <p>Distancia Haversine, ratios de flete/entrega, OOF bayesiano de vendedor, <code>StandardScaler</code> y <code>OneHotEncoder</code> (59 cols).</p>
        </div>
        <div class="flow-step s3">
          <div class="step-k">Paso 3 · Modelado</div>
          <h4>3 Familias de ML</h4>
          <p>Entrenamiento balanceado de Regresión Logística L2, XGBoost (hist) y Red Neuronal Residual en PyTorch con Early Stopping.</p>
        </div>
        <div class="flow-step s4">
          <div class="step-k">Paso 4 · Evaluación</div>
          <h4>Métricas + ROI CRM</h4>
          <p>Ajuste de umbral en Validación, evaluación sellada en Test (ROC/PR-AUC, F1, Lift@10%) y valoración económica en R$.</p>
        </div>
        <div class="flow-step s5">
          <div class="step-k">Paso 5 · Despliegue</div>
          <h4>App Streamlit Viva</h4>
          <p>Artefactos compactos (578 KB) integrados en <code>app.py</code> para simular pedidos, explorar casos reales y calcular ROI.</p>
        </div>
      </div>
    </div>

    <!-- FILA 3: EXPLICACIÓN DE LOS 3 MODELOS + EDA -->
    <div class="row-asymm">
      <div class="card">
        <div class="card-title"><span class="sec-num">04</span> Arquitectura de los 3 Modelos Comparados</div>
        <div style="display:flex; flex-direction:column; gap:3mm;">
          <div class="model-box">
            <h4>1. Regresión Logística Regularizada (Clásico Lineal — Línea Base)</h4>
            <p>Regularización L2 (<code>C=0.5</code>) con ponderación inversa por clase (<code>class_weight='balanced'</code>). Ofrece máxima transparencia mediante coeficientes estandarizados y latencia de inferencia de <strong>{lr['infer_ms_1k']} ms</strong> por cada 1,000 pedidos.</p>
          </div>
          <div class="model-box xgb">
            <h4>2. XGBoost Classifier (Ensamble Gradient Boosting — Modelo Campeón)</h4>
            <p>Árboles potenciados por gradiente (<code>max_depth=6</code>, <code>lr=0.04</code>, submuestreo 0.80, L1=1.0, L2=2.0, <code>scale_pos_weight=3.75</code>) con parada temprana en iteración <strong>{meta['xgb_best_iteration']}</strong>. Captura interacciones no lineales entre retraso, tamaño de carrito y vendedor en <strong>{xgb['train_seconds']} s</strong>.</p>
          </div>
          <div class="model-box mlp">
            <h4>3. Red Neuronal Tabular Profunda (<code>TabularRiskMLP</code> — PyTorch)</h4>
            <p>Perceptrón Multicapa de 4 bloques con proyección de 128 neuronas, <strong>conexión residual</strong>, <code>BatchNorm1d</code>, activación <code>SiLU</code> y <code>Dropout(0.25)</code>. Optimizada con <code>AdamW</code>, <code>BCEWithLogitsLoss</code> ponderada, <em>scheduler</em> coseno y Early Stopping (época óptima 6 de {meta['mlp_epochs_trained']}).</p>
          </div>
          <div style="margin-top:2mm;">
            <img class="fig-img" src="{img_cm}" alt="Matrices de Confusión" />
            <div class="fig-cap">Matrices de confusión en Test (n = 14,374) con umbrales calibrados en Validación.</div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span class="sec-num blue">05</span> Hallazgos EDA y Convergencia Deep Learning</div>
        <img class="fig-img" src="{img_eda}" alt="EDA Olist" style="margin-bottom:2.8mm;" />
        <img class="fig-img" src="{img_mlp}" alt="PyTorch MLP Curvas" />
        <div class="fig-cap">Arriba: distribución de puntajes y salto abrupto de insatisfacción tras +3 días de retraso. Abajo: pérdida BCE y ROC-AUC de validación de la red neuronal PyTorch.</div>
      </div>
    </div>

    <!-- FILA 4: COMPARATIVA CUANTITATIVA + GRÁFICOS ROC/PR + DRIVERS/ROI -->
    <div class="card">
      <div class="card-title"><span class="sec-num">06</span> Evaluación Comparativa Rigurosa en Conjunto de Prueba (14,374 Pedidos) e Impacto de Negocio</div>
      <table class="metrics">
        <thead>
          <tr>
            <th>Modelo</th>
            <th>ROC-AUC</th>
            <th>PR-AUC</th>
            <th>F1-Score</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>Prec@10%</th>
            <th>Lift@10%</th>
            <th>Brier</th>
            <th>Train (s)</th>
            <th>Ahorro CRM / 10k</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Regresión Logística (L2)</td>
            <td>{lr['roc_auc']:.4f}</td>
            <td>{lr['pr_auc']:.4f}</td>
            <td>{lr['f1']:.4f}</td>
            <td>{lr['precision']:.4f}</td>
            <td>{lr['recall']:.4f}</td>
            <td>{lr['precision_top10']*100:.1f}%</td>
            <td>{lr['lift_top10']:.2f}x</td>
            <td>{lr['brier']:.4f}</td>
            <td>{lr['train_seconds']:.2f}s</td>
            <td>R$ {lr['ahorro_neto_10k_brl']:,.0f}</td>
          </tr>
          <tr class="champ">
            <td>★ XGBoost (Ensamble GBDT)</td>
            <td>{xgb['roc_auc']:.4f}</td>
            <td>{xgb['pr_auc']:.4f}</td>
            <td>{xgb['f1']:.4f}</td>
            <td>{xgb['precision']:.4f}</td>
            <td>{xgb['recall']:.4f}</td>
            <td>{xgb['precision_top10']*100:.1f}%</td>
            <td>{xgb['lift_top10']:.2f}x</td>
            <td>{xgb['brier']:.4f}</td>
            <td>{xgb['train_seconds']:.2f}s</td>
            <td>R$ {xgb['ahorro_neto_10k_brl']:,.0f}</td>
          </tr>
          <tr>
            <td>Red Neuronal MLP (PyTorch)</td>
            <td>{mlp['roc_auc']:.4f}</td>
            <td>{mlp['pr_auc']:.4f}</td>
            <td>{mlp['f1']:.4f}</td>
            <td>{mlp['precision']:.4f}</td>
            <td>{mlp['recall']:.4f}</td>
            <td>{mlp['precision_top10']*100:.1f}%</td>
            <td>{mlp['lift_top10']:.2f}x</td>
            <td>{mlp['brier']:.4f}</td>
            <td>{mlp['train_seconds']:.2f}s</td>
            <td>R$ {mlp['ahorro_neto_10k_brl']:,.0f}</td>
          </tr>
        </tbody>
      </table>
      <div class="row-2col">
        <div>
          <img class="fig-img" src="{img_roc}" alt="Curvas ROC y PR" />
          <div class="fig-cap">Curvas ROC y Precision-Recall en Test: XGBoost y PyTorch MLP superan a la línea base en el segmento de alta precisión (&gt;85% en el extremo superior de riesgo).</div>
        </div>
        <div>
          <img class="fig-img" src="{img_imp}" alt="Importancia y ROI" />
          <div class="fig-cap">Izquierda: variables dominantes por ganancia XGBoost (entrega tardía, número de ítems, días de retraso y reputación del vendedor). Derecha: ahorro neto CRM por 10,000 pedidos.</div>
        </div>
      </div>
    </div>

    <!-- FILA 5: CAPTURAS STREAMLIT + CONCLUSIONES -->
    <div class="row-asymm">
      <div class="card">
        <div class="card-title"><span class="sec-num blue">07</span> Despliegue Interactivo en Tiempo Real (Streamlit)</div>
        <div class="shot-grid">
          <div class="shot-frame">
            <div class="shot-bar">Pestaña 1 · Simulador en vivo (3 modelos + alerta CRM)</div>
            <img src="{img_st1}" alt="Streamlit Simulador" />
          </div>
          <div class="shot-frame">
            <div class="shot-bar">Pestaña 2 · Comparativa interactiva &amp; calculadora de ROI</div>
            <img src="{img_st2}" alt="Streamlit Comparativa" />
          </div>
        </div>
        <p style="margin-top:2.5mm; font-size:8.4pt;">La interfaz <code>app.py</code> carga los tres modelos serializados, recalcula probabilidades y alertas CRM ante cualquier cambio de escenario logístico o comercial, e incluye un explorador de 400 pedidos reales del conjunto de prueba.</p>
      </div>

      <div class="card">
        <div class="card-title"><span class="sec-num navy">08</span> Conclusiones y Decisiones de Negocio</div>
        <ul>
          <li><strong>La promesa de entrega domina la experiencia:</strong> la condición de entrega tardía y los días de retraso explican más del 44% de la importancia relativa en XGBoost; los pedidos con más de +7 días superan el <strong>87%</strong> de insatisfacción.</li>
          <li><strong>Superioridad operativa de XGBoost en datos tabulares:</strong> lideró en ROC-AUC (<strong>0.7140</strong>), PR-AUC (<strong>0.5074</strong>), F1 (<strong>0.4562</strong>) y Precisión en el Top 10% (<strong>66.0%</strong>, Lift <strong>3.14x</strong>) con entrenamiento 8 veces más rápido que la red neuronal.</li>
          <li><strong>Competitividad del Deep Learning tabular:</strong> la red <code>TabularRiskMLP</code> en PyTorch empató prácticamente en PR-AUC (<strong>0.5032</strong>) y obtuvo la mejor sensibilidad (Recall <strong>0.5233</strong>), siendo útil en escenarios donde minimizar falsos negativos es prioritario.</li>
          <li><strong>Retorno financiero comprobable:</strong> focalizar incentivos preventivos de R$ 15 únicamente en el decil superior de riesgo genera un ahorro neto estimado de <strong>R$ 12,733 por cada 10,000 entregas</strong> (ROI aproximado del 84.9%).</li>
        </ul>
      </div>
    </div>

    <!-- FILA 6: ENLACES PÚBLICOS Y CÓDIGOS QR -->
    <section class="links-card">
      <div class="links-intro">
        <h3>Enlaces Públicos y Reproducibilidad</h3>
        <p>Escanee los códigos QR o haga clic directamente en los enlaces para acceder al código fuente y notebook ejecutado, probar la aplicación en Streamlit y ver la sustentación ejecutiva en YouTube.</p>
      </div>
      <div class="link-item">
        <img class="qr" src="{qr_repo}" alt="QR Repositorio" />
        <div class="link-text">
          <div class="ltitle">Repositorio GitHub &amp; Notebook (.ipynb)</div>
          <a href="{repo_url}">{repo_url}</a>
          <a href="{repo_url}/blob/main/notebooks/ACA1_Olist_Modelado_Comparativo.ipynb" style="margin-top:1mm; color:#93C5FD;">📓 Ver Notebook ejecutado (.ipynb)</a>
        </div>
      </div>
      <div class="link-item">
        <img class="qr" src="{qr_app}" alt="QR Streamlit" />
        <div class="link-text">
          <div class="ltitle">Aplicación Interactiva Streamlit</div>
          <a href="{app_url}">{app_url}</a>
        </div>
      </div>
      <div class="link-item">
        <img class="qr" src="{qr_video}" alt="QR Video YouTube" />
        <div class="link-text">
          <div class="ltitle">Video de Sustentación (YouTube)</div>
          <a href="{video_url}">{video_url}</a>
        </div>
      </div>
    </section>

  </main>

  <footer class="footer">
    <div><strong>Referencias:</strong> Olist (2018), <em>Brazilian E-Commerce Public Dataset by Olist</em>, Kaggle · Chen &amp; Guestrin (2016), <em>XGBoost</em>, KDD · Paszke et al. (2019), <em>PyTorch</em>, NeurIPS.</div>
    <div>CUN · Especialización en Inteligencia Artificial · ACA 1 (2026)</div>
  </footer>

</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera el Póster Infográfico Académico en PDF.")
    parser.add_argument("--repo", default="https://github.com/TU-USUARIO/aca1-olist-ml", help="URL pública del repositorio GitHub")
    parser.add_argument("--app", default="https://TU-APP-ACA1.streamlit.app", help="URL pública de la app en Streamlit Cloud")
    parser.add_argument("--video", default="https://youtu.be/TU-VIDEO-YOUTUBE", help="URL pública del video en YouTube")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    poster_dir = base_dir / "poster"
    poster_dir.mkdir(parents=True, exist_ok=True)

    html = build_poster_html(base_dir, args.repo, args.app, args.video)
    html_path = poster_dir / "poster_aca1.html"
    pdf_path = poster_dir / "ACA1_Poster_Infografico_Caballero_Castillo.pdf"
    preview_path = poster_dir / "poster_preview.png"

    html_path.write_text(html, encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1587, "height": 2600})
        page.goto(html_path.as_uri(), wait_until="networkidle")
        page.wait_for_timeout(800)
        # Medir altura real exacta del contenido en píxeles (96 DPI -> mm) y añadir 6 mm de margen inferior seguro
        content_height_px = page.evaluate("() => Math.ceil(document.body.getBoundingClientRect().height)")
        height_mm = round(content_height_px * 25.4 / 96.0 + 6.0, 1)
        page.pdf(
            path=str(pdf_path),
            width="420mm",
            height=f"{height_mm}mm",
            print_background=True,
            margin={"top": "0mm", "right": "0mm", "bottom": "0mm", "left": "0mm"},
            page_ranges="1",
        )
        page.screenshot(path=str(preview_path), full_page=True)
        browser.close()
    print(f"Altura dinámica exacta aplicada al PDF: 420mm x {height_mm}mm (contenido: {content_height_px}px)")

    # Copiar también el PDF en la raíz de ACA 1 para entrega inmediata en Cdigital
    top_pdf = base_dir.parent / "ACA1_Poster_Infografico_Caballero_Castillo.pdf"
    try:
        top_pdf.write_bytes(pdf_path.read_bytes())
        print(f"Copia lista en carpeta ACA 1: {top_pdf}")
    except PermissionError:
        print(f"Aviso: {top_pdf} está abierto en otro programa; cierra el visor PDF o usa la copia actualizada en {pdf_path}")

    print(f"Póster PDF generado: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    print(f"Vista previa PNG: {preview_path}")


if __name__ == "__main__":
    main()
