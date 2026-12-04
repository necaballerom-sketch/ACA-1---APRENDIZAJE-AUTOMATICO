"""
Productor del Video de Sustentación Ejecutiva (1920x1080, 30 fps, 3 a 5 min)
con dos voces neuronales colombianas alternadas (es-CO-GonzaloNeural y es-CO-SalomeNeural),
diapositivas ejecutivas renderizadas en Chrome, demostración REAL en vivo de Streamlit,
masterización de voz tipo podcast/YouTube (-16 LUFS) y fondo ambiental sutil.

Proyecto Integrador ACA 1 - Aprendizaje Automático (CUN)
Integrantes: Nicols Ernesto Caballero Modera & Paola Andrea Castillo Ruiz
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import re
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import truststore
from playwright.sync_api import sync_playwright

truststore.inject_into_ssl()
import edge_tts  # noqa: E402


VOICE_NICOLS = "es-CO-GonzaloNeural"
VOICE_PAOLA = "es-CO-SalomeNeural"

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def img_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def get_duration(media_path: Path) -> float:
    res = subprocess.run([FFMPEG, "-i", str(media_path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", res.stderr)
    if not m:
        raise RuntimeError(f"No se pudo leer duración de {media_path}")
    h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mn * 60 + s


def build_segments_plan() -> list[dict]:
    """Guion ejecutivo, natural y conciso (~4 min 25 s, estricto dentro de 3 a 5 min)."""
    return [
        {
            "id": "01_portada_nicols",
            "slide": "portada",
            "speaker": "Nicols Ernesto Caballero Modera",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_NICOLS,
            "rate": "+7%",
            "pitch": "-1Hz",
            "pad_after": 0.30,
            "text": (
                "Un saludo al docente Hamilton Rivera Flor y a los compañeros de la Especialización en Inteligencia Artificial de la CUN. "
                "Soy Nicols Caballero y junto con Paola Castillo presentamos nuestro ACA 1 de Aprendizaje Automático. "
                "En el marketplace Olist, el veintiuno por ciento de los pedidos entregados reciben calificaciones bajas de una a tres estrellas, "
                "y cuando hay retraso logístico, esa insatisfacción salta del diecisiete coma dos al sesenta y cinco coma tres por ciento."
            ),
        },
        {
            "id": "02_portada_paola",
            "slide": "portada",
            "speaker": "Paola Andrea Castillo Ruiz",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_PAOLA,
            "rate": "+7%",
            "pitch": "+0Hz",
            "pad_after": 0.45,
            "text": (
                "Hola a todos. El problema para CRM es enterarse solo después de publicada la reseña negativa. "
                "Nuestro objetivo fue integrar datos multi-tabla, comparar tres modelos de Machine Learning "
                "y desplegar una app en Streamlit para anticipar ese riesgo al completarse la entrega y activar acciones de retención."
            ),
        },
        {
            "id": "03_datos_paola",
            "slide": "arquitectura",
            "speaker": "Paola Andrea Castillo Ruiz",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_PAOLA,
            "rate": "+7%",
            "pitch": "+0Hz",
            "pad_after": 0.30,
            "text": (
                "Integramos las nueve tablas oficiales de Olist con más de un millón quinientos cincuenta mil registros brutos: "
                "órdenes, ítems, pagos, productos, categorías, clientes, vendedores, reseñas y más de un millón de puntos de geolocalización. "
                "Depuramos cuarenta y dos coordenadas GPS fuera de Brasil para calcular distancias exactas mediante la fórmula de Haversine."
            ),
        },
        {
            "id": "04_datos_nicols",
            "slide": "arquitectura",
            "speaker": "Nicols Ernesto Caballero Modera",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_NICOLS,
            "rate": "+7%",
            "pitch": "-1Hz",
            "pad_after": 0.45,
            "text": (
                "Para evitar fuga de datos, excluimos textos y fechas de reseñas y consolidamos noventa y cinco mil ochocientos veinticuatro pedidos "
                "con partición estratificada setenta, quince y quince por ciento. Imputación, escalado, codificación y la reputación histórica suavizada "
                "de cada vendedor se calcularon fuera de pliegue únicamente en entrenamiento."
            ),
        },
        {
            "id": "05_eda_nicols",
            "slide": "eda",
            "speaker": "Nicols Ernesto Caballero Modera",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_NICOLS,
            "rate": "+7%",
            "pitch": "-1Hz",
            "pad_after": 0.45,
            "text": (
                "El análisis exploratorio revela un punto de quiebre claro. Mientras las entregas anticipadas o a tiempo "
                "mantienen tasas de insatisfacción entre dieciséis y veintidós por ciento, superar tres días de retraso "
                "eleva el riesgo al setenta y dos por ciento, y pasar de siete días lo lleva por encima del ochenta y siete por ciento."
            ),
        },
        {
            "id": "06_modelos_paola",
            "slide": "modelos",
            "speaker": "Paola Andrea Castillo Ruiz",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_PAOLA,
            "rate": "+7%",
            "pitch": "+0Hz",
            "pad_after": 0.30,
            "text": (
                "Sobre treinta y tres variables explicativas —cincuenta y nueve codificadas— entrenamos tres familias distintas: "
                "una Regresión Logística regularizada L2 balanceada como línea base interpretable, "
                "y un ensamble XGBoost con regularización L1 y L2, submuestreo del ochenta por ciento y parada temprana en la iteración ciento treinta y dos."
            ),
        },
        {
            "id": "07_modelos_nicols",
            "slide": "modelos",
            "speaker": "Nicols Ernesto Caballero Modera",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_NICOLS,
            "rate": "+7%",
            "pitch": "-1Hz",
            "pad_after": 0.45,
            "text": (
                "Como tercer modelo implementamos la red neuronal Tabular Risk MLP en PyTorch: cuatro bloques con conexión residual, "
                "normalización por lotes, activación SiLU y Dropout del veinticinco por ciento. "
                "Con optimizador AdamW, pérdida ponderada y Early Stopping, alcanzó su mejor generalización en la sexta época sin sobreajuste."
            ),
        },
        {
            "id": "08_eval_paola",
            "slide": "evaluacion",
            "speaker": "Paola Andrea Castillo Ruiz",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_PAOLA,
            "rate": "+7%",
            "pitch": "+0Hz",
            "pad_after": 0.45,
            "text": (
                "En los catorce mil trescientos setenta y cuatro pedidos sellados de prueba, XGBoost lideró con ROC-AUC de cero punto setenta y uno cuarenta, "
                "PR-AUC de cero punto cincuenta setenta y cuatro y F1 de cero punto cuarenta y cinco sesenta y dos. "
                "La red neuronal PyTorch empató prácticamente en PR-AUC con cero punto cincuenta treinta y dos y logró el mayor Recall con cincuenta y dos coma tres por ciento."
            ),
        },
        {
            "id": "09_negocio_nicols",
            "slide": "negocio",
            "speaker": "Nicols Ernesto Caballero Modera",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_NICOLS,
            "rate": "+7%",
            "pitch": "-1Hz",
            "pad_after": 0.45,
            "text": (
                "La entrega tardía, el número de ítems, los días de retraso y el historial del vendedor dominan la importancia en XGBoost. "
                "Si CRM aplica un incentivo preventivo de quince reales solo al diez por ciento de pedidos de mayor riesgo, "
                "XGBoost logra sesenta y seis por ciento de precisión —tres coma catorce veces la tasa base— y un ahorro neto de doce mil setecientos treinta y tres reales por cada diez mil entregas."
            ),
        },
        {
            "id": "10_demo_paola",
            "slide": "live_demo_1",
            "speaker": "Paola Andrea Castillo Ruiz",
            "role": "Demostración en vivo · Streamlit",
            "voice": VOICE_PAOLA,
            "rate": "+7%",
            "pitch": "+0Hz",
            "pad_after": 0.30,
            "text": (
                "Veamos ahora nuestra aplicación en Streamlit funcionando en vivo. En el simulador cargamos un pedido crítico con nueve días de retraso y tres ítems: "
                "los tres modelos se ejecutan en paralelo y coinciden en activar la alerta roja de riesgo alto —noventa y seis coma cuatro por ciento en XGBoost y noventa y seis coma ocho en la red neuronal— con la acción CRM recomendada. "
                "Al cambiar en vivo desde la barra lateral al escenario de entrega óptima a tiempo, los tres algoritmos recalculan al instante hacia riesgo bajo en verde."
            ),
        },
        {
            "id": "11_demo_nicols",
            "slide": "live_demo_2",
            "speaker": "Nicols Ernesto Caballero Modera",
            "role": "Demostración en vivo · Streamlit",
            "voice": VOICE_NICOLS,
            "rate": "+7%",
            "pitch": "-1Hz",
            "pad_after": 0.45,
            "text": (
                "En la pestaña Comparativa y ROI se consultan las curvas interactivas ROC y Precision-Recall en Plotly "
                "y se simula en tiempo real el retorno económico ajustando costos de campaña y valor del cliente. "
                "Finalmente, el explorador de casos reales permite auditar pedidos del conjunto de prueba contrastando el puntaje real del cliente frente a las tres predicciones."
            ),
        },
        {
            "id": "12_cierre_paola",
            "slide": "cierre",
            "speaker": "Paola Andrea Castillo Ruiz",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_PAOLA,
            "rate": "+7%",
            "pitch": "+0Hz",
            "pad_after": 0.30,
            "text": (
                "En síntesis, el cumplimiento logístico determina la retención en e-commerce: XGBoost entrega el mejor equilibrio entre precisión, velocidad y retorno financiero, "
                "mientras la red neuronal en PyTorch destaca cuando se prioriza máxima sensibilidad."
            ),
        },
        {
            "id": "13_cierre_nicols",
            "slide": "cierre",
            "speaker": "Nicols Ernesto Caballero Modera",
            "role": "Integrante · Especialización en IA",
            "voice": VOICE_NICOLS,
            "rate": "+7%",
            "pitch": "-1Hz",
            "pad_after": 0.70,
            "text": (
                "El notebook reproducible, el repositorio y la app interactiva están enlazados mediante códigos QR en nuestro póster PDF. Muchas gracias por su atención."
            ),
        },
    ]


async def synthesize_all_voices(segments: list[dict], audio_dir: Path) -> None:
    audio_dir.mkdir(parents=True, exist_ok=True)
    for seg in segments:
        out_mp3 = audio_dir / f"{seg['id']}.mp3"
        comm = edge_tts.Communicate(
            text=seg["text"],
            voice=seg["voice"],
            rate=seg["rate"],
            pitch=seg["pitch"],
        )
        await comm.save(str(out_mp3))
        seg["audio_path"] = out_mp3
        seg["audio_dur"] = get_duration(out_mp3)
        seg["total_dur"] = seg["audio_dur"] + seg["pad_after"]


def render_slide_html(slide_key: str, speaker: str, role: str, progress_pct: float, assets: dict, meta: dict) -> str:
    is_nicols = "Nicols" in speaker
    spk_color = "#14B8A6" if is_nicols else "#6366F1"
    spk_initials = "NC" if is_nicols else "PC"

    m = meta["metrics_test"]
    lr = m["Regresión Logística"]
    xgb = m["XGBoost"]
    mlp = m["Red Neuronal MLP (PyTorch)"]

    body_content = ""
    if slide_key == "portada":
        body_content = f"""
        <div class="cover-wrap">
          <div class="tag">CORPORACIÓN UNIFICADA NACIONAL DE EDUCACIÓN SUPERIOR (CUN) · ESPECIALIZACIÓN EN IA</div>
          <h1>Predicción de Insatisfacción en E-Commerce Multi-Tabla con ML Clásico y Deep Learning</h1>
          <p class="lead">Modelado comparativo de Regresión Logística, XGBoost y Red Neuronal MLP en PyTorch sobre 9 tablas relacionales de Olist (1.55M registros) con despliegue interactivo en Streamlit.</p>
          <div class="cover-cards">
            <div class="cbox"><div class="cv">21.04%</div><div class="cl">Tasa global de insatisfacción (Score ≤ 3)</div></div>
            <div class="cbox alert"><div class="cv">17.2% → 65.3%</div><div class="cl">Salto de insatisfacción ante retraso logístico (3.8x)</div></div>
            <div class="cbox teal"><div class="cv">95,824</div><div class="cl">Pedidos entregados integrados sin fuga de datos</div></div>
          </div>
          <div class="authors-bar">
            <div><strong>Integrantes:</strong> Nicols Ernesto Caballero Modera &nbsp;|&nbsp; Paola Andrea Castillo Ruiz</div>
            <div><strong>Asignatura:</strong> Aprendizaje Automático &nbsp;|&nbsp; <strong>Docente:</strong> Hamilton Rivera Flor</div>
          </div>
        </div>
        """
    elif slide_key == "arquitectura":
        body_content = """
        <div class="slide-head"><span class="pill">01 · ARQUITECTURA DE DATOS</span><h2>Integración Multi-Fuente (9 Tablas Olist) y Control Zero Data Leakage</h2></div>
        <div class="two-col">
          <div class="panel">
            <h3>9 Tablas Relacionales — 1,550,922 Registros Brutos</h3>
            <div class="grid-3">
              <div class="tcard"><b>orders</b><span>99,441 pedidos</span></div>
              <div class="tcard"><b>order_items</b><span>112,650 líneas</span></div>
              <div class="tcard"><b>order_payments</b><span>103,886 pagos</span></div>
              <div class="tcard"><b>products</b><span>32,951 ítems</span></div>
              <div class="tcard"><b>categories</b><span>71 traducciones</span></div>
              <div class="tcard"><b>customers</b><span>99,441 clientes</span></div>
              <div class="tcard"><b>sellers</b><span>3,095 vendedores</span></div>
              <div class="tcard"><b>reviews</b><span>99,224 reseñas</span></div>
              <div class="tcard hl"><b>geolocation</b><span>1,000,163 GPS</span></div>
            </div>
            <div class="note-box">✓ <b>42 coordenadas GPS fuera de Brasil</b> eliminadas antes de calcular la distancia geodésica <b>Haversine (km)</b> entre cliente y vendedor.</div>
          </div>
          <div class="panel">
            <h3>Ingeniería de Variables y Control Sin Fuga de Datos</h3>
            <ul class="big-list">
              <li><b>Exclusión estricta post-encuesta:</b> sin textos ni fechas de <code>order_reviews</code> como predictores.</li>
              <li><b>Partición estratificada sellada:</b> 70% Train (67,076) · 15% Val (14,374) · 15% Test (14,374).</li>
              <li><b>33 variables → 59 codificadas:</b> logística, carrito, flete/precio, catálogo, geografía y estacionalidad.</li>
              <li><b>Reputación histórica del vendedor:</b> suavizado bayesiano (<i>m</i>=15) 5-fold Out-of-Fold calculado únicamente sobre Train.</li>
            </ul>
          </div>
        </div>
        """
    elif slide_key == "eda":
        body_content = f"""
        <div class="slide-head"><span class="pill">02 · ANÁLISIS EXPLORATORIO</span><h2>Impacto No Lineal del Retraso Logístico en la Satisfacción</h2></div>
        <div class="fig-panel">
          <img src="{assets['eda']}" class="main-fig" />
          <div class="bottom-strip">
            <div class="bstat"><b>16.4% – 22.6%</b><span>Entregas anticipadas o a tiempo</span></div>
            <div class="bstat warn"><b>72.1%</b><span>Retraso entre +3 y +7 días</span></div>
            <div class="bstat danger"><b>87.4%</b><span>Retraso superior a +7 días</span></div>
          </div>
        </div>
        """
    elif slide_key == "modelos":
        body_content = f"""
        <div class="slide-head"><span class="pill">03 · MODELADO COMPARATIVO</span><h2>3 Familias Algorítmicas sobre 59 Variables Codificadas</h2></div>
        <div class="two-col" style="grid-template-columns: 0.95fr 1.05fr;">
          <div style="display:flex; flex-direction:column; gap:18px;">
            <div class="mcard">
              <div class="mhead"><span>1. Regresión Logística (L2)</span><span class="mtag">Clásico Lineal</span></div>
              <p>Regularización L2 (<code>C=0.5</code>), balanceo inverso por clase (<code>balanced</code>). Máxima interpretabilidad y 0.13 ms por cada 1,000 predicciones.</p>
            </div>
            <div class="mcard teal">
              <div class="mhead"><span>2. XGBoost Classifier</span><span class="mtag teal">Ensamble GBDT · Campeón</span></div>
              <p>Árboles potenciados (<code>max_depth=6</code>, <code>lr=0.04</code>, L1=1.0, L2=2.0, <code>scale_pos_weight=3.75</code>). Parada temprana en iteración 132 (1.79 s).</p>
            </div>
            <div class="mcard blue">
              <div class="mhead"><span>3. TabularRiskMLP (PyTorch)</span><span class="mtag blue">Deep Learning</span></div>
              <p>4 bloques (128 → 128 residual → 64 → 1) con <code>BatchNorm1d</code>, <code>SiLU</code>, <code>Dropout(0.25)</code>, <code>AdamW</code> y Early Stopping (mejor época: 6).</p>
            </div>
          </div>
          <div class="panel" style="justify-content:center;">
            <h3 style="margin-bottom:14px;">Curvas de Convergencia — Red Neuronal PyTorch MLP</h3>
            <img src="{assets['mlp']}" class="main-fig" style="max-height:560px;" />
          </div>
        </div>
        """
    elif slide_key == "evaluacion":
        body_content = f"""
        <div class="slide-head"><span class="pill">04 · EVALUACIÓN CUANTITATIVA</span><h2>Resultados en el Conjunto de Prueba Sellado (14,374 Pedidos)</h2></div>
        <table class="tbl-slide">
          <thead>
            <tr>
              <th>Modelo</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1-Score</th><th>Precision</th><th>Recall</th><th>Prec@10%</th><th>Lift@10%</th><th>Train (s)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Regresión Logística (L2)</td><td>{lr['roc_auc']:.4f}</td><td>{lr['pr_auc']:.4f}</td><td>{lr['f1']:.4f}</td><td>{lr['precision']:.4f}</td><td>{lr['recall']:.4f}</td><td>{lr['precision_top10']*100:.1f}%</td><td>{lr['lift_top10']:.2f}x</td><td>{lr['train_seconds']:.2f}s</td></tr>
            <tr class="win"><td>★ XGBoost (Ensamble GBDT)</td><td>{xgb['roc_auc']:.4f}</td><td>{xgb['pr_auc']:.4f}</td><td>{xgb['f1']:.4f}</td><td>{xgb['precision']:.4f}</td><td>{xgb['recall']:.4f}</td><td>{xgb['precision_top10']*100:.1f}%</td><td>{xgb['lift_top10']:.2f}x</td><td>{xgb['train_seconds']:.2f}s</td></tr>
            <tr><td>Red Neuronal MLP (PyTorch)</td><td>{mlp['roc_auc']:.4f}</td><td>{mlp['pr_auc']:.4f}</td><td>{mlp['f1']:.4f}</td><td>{mlp['precision']:.4f}</td><td>{mlp['recall']:.4f}</td><td>{mlp['precision_top10']*100:.1f}%</td><td>{mlp['lift_top10']:.2f}x</td><td>{mlp['train_seconds']:.2f}s</td></tr>
          </tbody>
        </table>
        <div class="fig-panel" style="padding:16px 24px;">
          <img src="{assets['roc']}" class="main-fig" style="max-height:480px;" />
        </div>
        """
    elif slide_key == "negocio":
        body_content = f"""
        <div class="slide-head"><span class="pill">05 · DRIVERS E IMPACTO FINANCIERO</span><h2>Interpretabilidad de Variables y Valor Económico CRM</h2></div>
        <div class="fig-panel">
          <img src="{assets['imp']}" class="main-fig" style="max-height:540px;" />
          <div class="bottom-strip">
            <div class="bstat"><b>66.0% Prec@10%</b><span>Lift 3.14x frente a la tasa base (21.0%)</span></div>
            <div class="bstat teal"><b>R$ 12,733 / 10k</b><span>Ahorro neto CRM con cupón preventivo de R$ 15</span></div>
            <div class="bstat blue"><b>84.9% ROI</b><span>Retorno estimado de campaña focalizada</span></div>
          </div>
        </div>
        """
    elif slide_key == "cierre":
        body_content = """
        <div class="slide-head"><span class="pill">07 · CONCLUSIONES Y ENTREGABLES</span><h2>Síntesis Ejecutiva y Reproducibilidad del Proyecto</h2></div>
        <div class="two-col">
          <div class="panel">
            <h3>Conclusiones Clave</h3>
            <ul class="big-list">
              <li><b>Promesa logística como factor central:</b> entrega tardía y días de retraso explican más del 44% de la importancia predictiva.</li>
              <li><b>XGBoost lidera en producción tabular:</b> mejor ROC-AUC (0.7140), PR-AUC (0.5074), Prec@10% (66.0%) y ahorro CRM (R$ 12,733 / 10k) con entrenamiento en 1.79 s.</li>
              <li><b>Deep Learning tabular competitivo:</b> PyTorch <code>TabularRiskMLP</code> alcanza el mayor Recall (52.3%) y empata prácticamente en PR-AUC (0.5032).</li>
            </ul>
          </div>
          <div class="panel dark-box">
            <h3 style="color:#99F6E4;">Entregables Integrados en el Póster PDF</h3>
            <ul class="big-list light">
              <li>📓 <b>Notebook Jupyter (.ipynb):</b> ejecutado end-to-end con métricas y gráficos embebidos.</li>
              <li>💻 <b>Aplicación Streamlit (app.py):</b> inferencia en vivo de los 3 modelos, calculadora ROI y casos reales.</li>
              <li>📄 <b>Póster Infográfico Académico:</b> enlaces clicables y códigos QR directos a GitHub, App y YouTube.</li>
            </ul>
            <div class="thanks">¡Muchas gracias! · Nicols Caballero &amp; Paola Castillo · CUN (2026)</div>
          </div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1920px; height: 1080px; overflow: hidden;
    font-family: 'Segoe UI', Arial, sans-serif;
    background: radial-gradient(circle at 15% 15%, #162447 0%, #0B132B 58%, #070D1D 100%);
    color: #F8FAFC;
    padding: 58px 80px 104px 80px;
    display: flex; flex-direction: column; justify-content: center;
    position: relative;
  }}
  .tag {{
    display: inline-block; background: rgba(20,184,166,0.16); border: 1px solid rgba(45,212,191,0.4);
    color: #5EEAD4; font-size: 18px; font-weight: 700; letter-spacing: 0.08em;
    padding: 9px 18px; border-radius: 999px; margin-bottom: 28px;
  }}
  .cover-wrap h1 {{ font-size: 62px; line-height: 1.12; font-weight: 800; max-width: 1550px; margin-bottom: 24px; }}
  .cover-wrap .lead {{ font-size: 27px; color: #CBD5E1; line-height: 1.45; max-width: 1460px; margin-bottom: 44px; }}
  .cover-cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 26px; margin-bottom: 42px; }}
  .cbox {{
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.16);
    border-top: 6px solid #38BDF8; border-radius: 18px; padding: 28px 32px;
  }}
  .cbox.alert {{ border-top-color: #F87171; }}
  .cbox.teal {{ border-top-color: #14B8A6; }}
  .cbox .cv {{ font-size: 50px; font-weight: 800; color: #FFFFFF; margin-bottom: 8px; }}
  .cbox .cl {{ font-size: 21px; color: #CBD5E1; }}
  .authors-bar {{
    background: rgba(255,255,255,0.08); border-radius: 14px; padding: 22px 30px;
    display: flex; justify-content: space-between; font-size: 22px; color: #E2E8F0;
    border: 1px solid rgba(255,255,255,0.15);
  }}
  .slide-head {{ margin-bottom: 28px; }}
  .pill {{
    display: inline-block; background: #0F766E; color: #FFFFFF; font-size: 16px; font-weight: 800;
    letter-spacing: 0.08em; padding: 6px 14px; border-radius: 8px; margin-bottom: 10px;
  }}
  .slide-head h2 {{ font-size: 42px; font-weight: 800; color: #FFFFFF; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 30px; flex: 1; align-items: stretch; }}
  .panel {{
    background: #FFFFFF; color: #0F172A; border-radius: 20px; padding: 30px 34px;
    display: flex; flex-direction: column; box-shadow: 0 18px 40px rgba(0,0,0,0.32);
  }}
  .panel.dark-box {{ background: rgba(15,23,42,0.86); color: #F8FAFC; border: 1px solid rgba(94,234,212,0.35); }}
  .panel h3 {{ font-size: 26px; font-weight: 800; margin-bottom: 20px; color: #0F172A; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 22px; }}
  .tcard {{
    background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 6px solid #0284C7;
    border-radius: 12px; padding: 14px 16px; display: flex; flex-direction: column; gap: 4px;
  }}
  .tcard.hl {{ border-left-color: #0F766E; background: #F0FDFA; }}
  .tcard b {{ font-family: Consolas, monospace; font-size: 19px; color: #0F172A; }}
  .tcard span {{ font-size: 16px; color: #475569; }}
  .note-box {{
    margin-top: auto; background: #ECFDF5; border: 1px solid #6EE7B7; border-radius: 12px;
    padding: 16px 20px; font-size: 20px; color: #065F46; line-height: 1.4;
  }}
  .big-list {{ padding-left: 26px; display: flex; flex-direction: column; gap: 20px; }}
  .big-list li {{ font-size: 23px; line-height: 1.42; color: #1E293B; }}
  .big-list.light li {{ color: #E2E8F0; }}
  .fig-panel {{
    background: #FFFFFF; border-radius: 20px; padding: 24px 30px; flex: 1;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    box-shadow: 0 18px 40px rgba(0,0,0,0.32);
  }}
  .main-fig {{ width: 100%; height: auto; max-height: 600px; object-fit: contain; }}
  .bottom-strip {{
    width: 100%; display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 18px;
  }}
  .bstat {{
    background: #F1F5F9; border-radius: 12px; padding: 14px 20px; text-align: center;
    border-left: 6px solid #0284C7;
  }}
  .bstat.warn {{ border-left-color: #EA580C; background: #FFF7ED; }}
  .bstat.danger {{ border-left-color: #DC2626; background: #FEF2F2; }}
  .bstat.teal {{ border-left-color: #0F766E; background: #F0FDFA; }}
  .bstat.blue {{ border-left-color: #2563EB; background: #EFF6FF; }}
  .bstat b {{ display: block; font-size: 26px; color: #0F172A; }}
  .bstat span {{ font-size: 17px; color: #475569; }}
  .mcard {{
    background: #FFFFFF; color: #0F172A; border-radius: 16px; padding: 22px 26px;
    border-left: 8px solid #64748B; box-shadow: 0 10px 24px rgba(0,0,0,0.22);
  }}
  .mcard.teal {{ border-left-color: #0F766E; }}
  .mcard.blue {{ border-left-color: #2563EB; }}
  .mhead {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
  .mhead span:first-child {{ font-size: 24px; font-weight: 800; }}
  .mtag {{ background: #E2E8F0; color: #334155; font-size: 15px; font-weight: 700; padding: 4px 12px; border-radius: 999px; }}
  .mtag.teal {{ background: #CCFBF1; color: #0F766E; }}
  .mtag.blue {{ background: #DBEAFE; color: #1D4ED8; }}
  .mcard p {{ font-size: 19.5px; line-height: 1.4; color: #334155; }}
  table.tbl-slide {{
    width: 100%; border-collapse: collapse; background: #FFFFFF; border-radius: 14px;
    overflow: hidden; margin-bottom: 20px; font-size: 20px; color: #0F172A;
  }}
  table.tbl-slide th {{ background: #1E293B; color: #FFFFFF; padding: 14px 12px; text-align: center; }}
  table.tbl-slide th:first-child {{ text-align: left; padding-left: 22px; }}
  table.tbl-slide td {{ padding: 13px 12px; text-align: center; border-bottom: 1px solid #E2E8F0; }}
  table.tbl-slide td:first-child {{ text-align: left; padding-left: 22px; font-weight: 700; }}
  table.tbl-slide tr.win td {{ background: #ECFDF5; color: #065F46; font-weight: 800; }}
  .thanks {{
    margin-top: auto; background: rgba(20,184,166,0.2); border: 1px solid rgba(45,212,191,0.45);
    color: #99F6E4; padding: 18px 22px; border-radius: 12px; font-size: 22px; font-weight: 700; text-align: center;
  }}

  /* SPEAKER BAR */
  .speaker-bar {{
    position: absolute; bottom: 26px; left: 80px; right: 80px;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .spk-pill {{
    display: flex; align-items: center; gap: 14px;
    background: rgba(15, 23, 42, 0.90); border: 2px solid {spk_color};
    padding: 10px 22px 10px 12px; border-radius: 999px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.4);
  }}
  .spk-avatar {{
    width: 42px; height: 42px; border-radius: 50%; background: {spk_color};
    color: #FFFFFF; font-weight: 800; font-size: 17px;
    display: flex; align-items: center; justify-content: center;
  }}
  .spk-name {{ font-size: 19px; font-weight: 800; color: #FFFFFF; line-height: 1.1; }}
  .spk-role {{ font-size: 14px; color: #CBD5E1; }}
  .brand-right {{ font-size: 17px; color: #94A3B8; font-weight: 600; }}
  .prog-track {{
    position: absolute; bottom: 0; left: 0; width: 100%; height: 8px; background: rgba(255,255,255,0.12);
  }}
  .prog-fill {{
    height: 100%; width: {progress_pct:.1f}%; background: linear-gradient(90deg, #14B8A6, #3B82F6);
  }}
</style>
</head>
<body>
  {body_content}
  <div class="speaker-bar">
    <div class="spk-pill">
      <div class="spk-avatar">{spk_initials}</div>
      <div>
        <div class="spk-name">{speaker}</div>
        <div class="spk-role">{role}</div>
      </div>
    </div>
    <div class="brand-right">CUN · Especialización en Inteligencia Artificial · ACA 1</div>
  </div>
  <div class="prog-track"><div class="prog-fill"></div></div>
</body>
</html>
"""


def render_overlay_pill(speaker: str, role: str, out_png: Path) -> None:
    """Genera un overlay PNG transparente (1920x1080) para identificar al expositor sobre el video en vivo de Streamlit."""
    is_nicols = "Nicols" in speaker
    spk_color = "#14B8A6" if is_nicols else "#6366F1"
    spk_initials = "NC" if is_nicols else "PC"
    html = f"""<!DOCTYPE html>
    <html><head><meta charset="UTF-8"><style>
      html, body {{ width:1920px; height:1080px; margin:0; background:transparent; font-family:'Segoe UI',Arial,sans-serif; position:relative; }}
      .pill {{
        position:absolute; bottom:24px; right:28px; display:flex; align-items:center; gap:14px;
        background:rgba(11,19,43,0.92); border:2px solid {spk_color};
        padding:10px 22px 10px 12px; border-radius:999px; box-shadow:0 8px 24px rgba(0,0,0,0.45);
      }}
      .av {{ width:40px; height:40px; border-radius:50%; background:{spk_color}; color:#fff; font-weight:800; font-size:16px; display:flex; align-items:center; justify-content:center; }}
      .nm {{ color:#fff; font-size:18px; font-weight:800; line-height:1.1; }}
      .rl {{ color:#99F6E4; font-size:13.5px; font-weight:600; }}
    </style></head>
    <body>
      <div class="pill">
        <div class="av">{spk_initials}</div>
        <div><div class="nm">{speaker}</div><div class="rl">● {role}</div></div>
      </div>
    </body></html>
    """
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        page = b.new_page(viewport={"width": 1920, "height": 1080})
        page.set_content(html)
        page.screenshot(path=str(out_png), omit_background=True)
        b.close()


def generate_ambient_pad_wav(out_wav: Path, duration_sec: float, sr: int = 44100) -> None:
    """Genera una pista ambiental cálida y sutil (acordes suaves tipo documental corporativo)."""
    n_samples = int((duration_sec + 1.0) * sr)
    t = np.linspace(0, duration_sec + 1.0, n_samples, endpoint=False, dtype=np.float32)

    # Progresión suave cada 8 segundos: Cmaj7 -> Am7 -> Fmaj7 -> G6
    chords = [
        [130.81, 196.00, 246.94, 329.63],  # C3, G3, B3, E4
        [110.00, 164.81, 220.00, 261.63],  # A2, E3, A3, C4
        [174.61, 220.00, 261.63, 329.63],  # F3, A3, C4, E4
        [146.83, 196.00, 246.94, 293.66],  # D3, G3, B3, D4
    ]
    chord_len = 8.0
    sig = np.zeros(n_samples, dtype=np.float32)
    idx_chord = ((t // chord_len).astype(int)) % len(chords)
    phase_in_chord = (t % chord_len) / chord_len
    # Envolvente suave tipo seno por compás para evitar clics
    env_bar = np.sin(np.pi * phase_in_chord) ** 0.45

    for ci, freqs in enumerate(chords):
        mask = idx_chord == ci
        if not np.any(mask):
            continue
        tm = t[mask]
        val = np.zeros_like(tm)
        for fi, f in enumerate(freqs):
            w = 0.30 if fi == 0 else 0.18
            # Pequeño detune cálido
            val += w * np.sin(2.0 * np.pi * f * tm) + (w * 0.45) * np.sin(2.0 * np.pi * (f * 1.002) * tm)
        sig[mask] = val * env_bar[mask]

    # Fade in 2.5s y fade out 3.0s
    fade_in = min(int(2.5 * sr), n_samples // 4)
    fade_out = min(int(3.0 * sr), n_samples // 4)
    sig[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    sig[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    # Normalizar a nivel sutil para música de fondo (-28 dB aprox al mezclar)
    peak = float(np.max(np.abs(sig))) + 1e-6
    sig = (sig / peak) * 0.18
    pcm = (sig * 32767.0).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def run_ff(args: list[str]) -> None:
    res = subprocess.run([FFMPEG, "-y"] + args, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg falló:\n{' '.join(args)}\n{res.stderr[-1500:]}")


def main() -> None:
    base_dir = Path(__file__).resolve().parents[1]
    vid_dir = base_dir / "video"
    audio_dir = vid_dir / "audio"
    slides_dir = vid_dir / "slides_png"
    clips_dir = vid_dir / "clips"
    slides_dir.mkdir(parents=True, exist_ok=True)

    with open(base_dir / "models" / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    fig_dir = base_dir / "outputs" / "figures"
    assets = {
        "eda": img_uri(fig_dir / "01_eda_insatisfaccion_logistica.png"),
        "roc": img_uri(fig_dir / "02_roc_pr_comparativa.png"),
        "mlp": img_uri(fig_dir / "04_pytorch_mlp_curvas.png"),
        "imp": img_uri(fig_dir / "05_importancia_e_impacto_negocio.png"),
    }

    segments = build_segments_plan()

    # 1) Sintetizar todas las voces neuronales colombianas
    print("1/5 Sintetizando locución neuronal (Gonzalo + Salomé es-CO)...")
    asyncio.run(synthesize_all_voices(segments, audio_dir))
    total_duration = sum(s["total_dur"] for s in segments)
    print(f"Duración total estimada del video: {total_duration:.2f} s ({total_duration/60:.2f} min)")

    # Guardar guion legible en Markdown
    guion_lines = [
        "# Guion de Sustentación — Proyecto Integrador ACA 1 (CUN)\n",
        f"**Duración total:** {int(total_duration // 60)} min {int(round(total_duration % 60)):02d} s  ",
        "**Voces:** Nicols Ernesto Caballero Modera (`es-CO-GonzaloNeural`) & Paola Andrea Castillo Ruiz (`es-CO-SalomeNeural`)\n",
    ]
    t_acc = 0.0
    for s in segments:
        guion_lines.append(
            f"### [{int(t_acc//60):02d}:{int(t_acc%60):02d}] {s['speaker']} — `{s['slide']}` ({s['audio_dur']:.1f}s)\n"
            f"{s['text']}\n"
        )
        t_acc += s["total_dur"]
    (vid_dir / "guion_sustentacion.md").write_text("\n".join(guion_lines), encoding="utf-8")

    # 2) Renderizar diapositivas PNG 1920x1080 en Chrome
    print("2/5 Renderizando diapositivas 1080p y overlays de demo en vivo...")
    elapsed_so_far = 0.0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        for seg in segments:
            prog = min(100.0, (elapsed_so_far + seg["total_dur"]) / total_duration * 100.0)
            elapsed_so_far += seg["total_dur"]
            if seg["slide"].startswith("live_demo"):
                continue
            html = render_slide_html(seg["slide"], seg["speaker"], seg["role"], prog, assets, meta)
            page.set_content(html, wait_until="load")
            page.wait_for_timeout(120)
            png_path = slides_dir / f"{seg['id']}.png"
            page.screenshot(path=str(png_path))
            seg["slide_png"] = png_path
        browser.close()

    # Overlays transparentes para las dos partes de la demo en vivo
    ov_paola = slides_dir / "overlay_paola.png"
    ov_nicols = slides_dir / "overlay_nicols.png"
    render_overlay_pill("Paola Andrea Castillo Ruiz", "Demo en vivo · Simulador Streamlit", ov_paola)
    render_overlay_pill("Nicols Ernesto Caballero Modera", "Demo en vivo · Comparativa y Casos Reales", ov_nicols)

    # 3) Preparar segmentos de video sincronizados con audio
    print("3/5 Construyendo segmentos 1080p sincronizados...")
    live1_webm = clips_dir / "demo_part1_simulador.webm"
    live2_webm = clips_dir / "demo_part2_tabs.webm"
    # Recortar 1.8s iniciales de carga en cada clip para entrar directo con la pantalla 100% nítida
    trim1_start = 1.8
    trim2_start = 2.8
    live1_usable = max(1.0, get_duration(live1_webm) - trim1_start)
    live2_usable = max(1.0, get_duration(live2_webm) - trim2_start)

    demo_segs = [s for s in segments if s["slide"].startswith("live_demo")]
    demo_part1_dur = demo_segs[0]["total_dur"]
    demo_part2_dur = demo_segs[1]["total_dur"]
    speed1 = demo_part1_dur / live1_usable
    speed2 = demo_part2_dur / live2_usable

    seg_mp4s: list[Path] = []
    for idx, seg in enumerate(segments):
        seg_out = clips_dir / f"seg_{idx:02d}_{seg['id']}.mp4"
        dur = seg["total_dur"]
        if seg["slide"] == "live_demo_1":
            run_ff(
                [
                    "-ss", f"{trim1_start:.2f}", "-i", str(live1_webm),
                    "-i", str(ov_paola),
                    "-i", str(seg["audio_path"]),
                    "-filter_complex",
                    f"[0:v]setpts={speed1:.6f}*PTS,trim=start=0:duration={dur:.3f},setpts=PTS-STARTPTS,fps=30,format=yuv420p[v0];"
                    f"[v0][1:v]overlay=0:0,fade=t=in:st=0:d=0.35[vout];"
                    f"[2:a]aresample=44100,aformat=channel_layouts=stereo,apad=pad_dur={seg['pad_after']:.3f},atrim=0:{dur:.3f}[aout]",
                    "-map", "[vout]", "-map", "[aout]",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k",
                    str(seg_out),
                ]
            )
        elif seg["slide"] == "live_demo_2":
            run_ff(
                [
                    "-ss", f"{trim2_start:.2f}", "-i", str(live2_webm),
                    "-i", str(ov_nicols),
                    "-i", str(seg["audio_path"]),
                    "-filter_complex",
                    f"[0:v]setpts={speed2:.6f}*PTS,trim=start=0:duration={dur:.3f},setpts=PTS-STARTPTS,fps=30,format=yuv420p[v0];"
                    f"[v0][1:v]overlay=0:0,fade=t=out:st={max(0.0, dur-0.35):.3f}:d=0.35[vout];"
                    f"[2:a]aresample=44100,aformat=channel_layouts=stereo,apad=pad_dur={seg['pad_after']:.3f},atrim=0:{dur:.3f}[aout]",
                    "-map", "[vout]", "-map", "[aout]",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k",
                    str(seg_out),
                ]
            )
        else:
            prev_slide = segments[idx - 1]["slide"] if idx > 0 else None
            next_slide = segments[idx + 1]["slide"] if idx + 1 < len(segments) else None
            vf_parts = ["fps=30", "format=yuv420p"]
            if prev_slide != seg["slide"]:
                vf_parts.append("fade=t=in:st=0:d=0.30")
            if next_slide != seg["slide"]:
                vf_parts.append(f"fade=t=out:st={max(0.0, dur-0.30):.3f}:d=0.30")
            vf = ",".join(vf_parts)
            run_ff(
                [
                    "-loop", "1", "-t", f"{dur:.3f}", "-i", str(seg["slide_png"]),
                    "-i", str(seg["audio_path"]),
                    "-filter_complex",
                    f"[0:v]{vf}[vout];"
                    f"[1:a]aresample=44100,aformat=channel_layouts=stereo,apad=pad_dur={seg['pad_after']:.3f},atrim=0:{dur:.3f}[aout]",
                    "-map", "[vout]", "-map", "[aout]",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k",
                    str(seg_out),
                ]
            )
        seg_mp4s.append(seg_out)

    # 4) Concatenar todos los segmentos
    print("4/5 Concatenando segmentos y generando pista ambiental sutil...")
    concat_txt = clips_dir / "concat_list.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_mp4s),
        encoding="utf-8",
    )
    raw_concat = clips_dir / "raw_concat.mp4"
    run_ff(["-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(raw_concat)])

    final_dur = get_duration(raw_concat)
    pad_wav = clips_dir / "ambient_pad.wav"
    generate_ambient_pad_wav(pad_wav, final_dur)

    # 5) Masterización final de voz (EQ + compresor + loudnorm -16 LUFS) + mezcla sutil con pad ambiental
    print("5/5 Masterizando audio vocal estilo estudio y exportando MP4 final 1080p...")
    final_mp4 = vid_dir / "ACA1_Sustentacion_Caballero_Castillo.mp4"
    run_ff(
        [
            "-i", str(raw_concat),
            "-i", str(pad_wav),
            "-filter_complex",
            "[0:a]highpass=f=75,equalizer=f=220:t=q:w=1.2:g=1.5,equalizer=f=3200:t=q:w=1.4:g=2.0,"
            "acompressor=threshold=-20dB:ratio=2.4:attack=15:release=140:makeup=2,"
            "loudnorm=I=-16:TP=-1.5:LRA=11[vox];"
            "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=0.14[bgm];"
            "[vox][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(final_mp4),
        ]
    )

    # Copiar también en la carpeta raíz ACA 1 para fácil acceso/subida a YouTube
    top_mp4 = base_dir.parent / "ACA1_Sustentacion_Caballero_Castillo.mp4"
    top_mp4.write_bytes(final_mp4.read_bytes())

    dur_check = get_duration(final_mp4)
    print(f"\nVIDEO FINAL LISTO: {final_mp4}")
    print(f"Copia en carpeta ACA 1: {top_mp4}")
    print(f"Duración exacta: {int(dur_check//60)}m {dur_check%60:05.2f}s ({dur_check:.2f} s) | Tamaño: {final_mp4.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
