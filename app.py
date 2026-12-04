"""
Aplicación Interactiva Streamlit - Proyecto Integrador ACA 1
Predicción de Riesgo de Insatisfacción del Cliente en E-Commerce (Olist - 9 Tablas)

Corporación Unificada Nacional de Educación Superior (CUN)
Especialización en Inteligencia Artificial | Aprendizaje Automático
Docente: Hamilton Rivera Flor
Integrantes: Nicols Ernesto Caballero Modera & Paola Andrea Castillo Ruiz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from mlp_model import TabularRiskMLP


st.set_page_config(
    page_title="ACA 1 | Monitor Predictivo de Insatisfacción Olist",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1320px; }
    .hero-card {
        background: linear-gradient(125deg, #0F172A 0%, #1E293B 55%, #0F766E 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-card h1 { font-size: 1.75rem; margin: 0 0 0.35rem 0; color: #FFFFFF; font-weight: 700; }
    .hero-card p { margin: 0; color: #E2E8F0; font-size: 0.96rem; line-height: 1.45; }
    .badge-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.85rem; }
    .badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #F8FAFC;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; font-weight: 600; }
    .kpi-value { font-size: 1.65rem; font-weight: 800; color: #0F172A; margin: 0.15rem 0; }
    .kpi-sub { font-size: 0.82rem; color: #475569; }
    .risk-high {
        background: #FEF2F2; border-left: 5px solid #DC2626; padding: 1rem 1.2rem;
        border-radius: 10px; color: #7F1D1D;
    }
    .risk-med {
        background: #FFFBEB; border-left: 5px solid #D97706; padding: 1rem 1.2rem;
        border-radius: 10px; color: #78350F;
    }
    .risk-low {
        background: #ECFDF5; border-left: 5px solid #059669; padding: 1rem 1.2rem;
        border-radius: 10px; color: #064E3B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


SCENARIOS = {
    "Personalizado": None,
    "Entrega Óptima (A tiempo, mismo estado)": {
        "dias_entrega_estimada": 16.0,
        "dias_retraso": -6.0,
        "horas_aprobacion": 2.0,
        "dias_despacho_carrier": 1.8,
        "num_items": 1,
        "num_vendedores": 1,
        "precio_total": 120.0,
        "flete_total": 14.0,
        "num_cuotas": 2,
        "metodo_pago_principal": "credit_card",
        "categoria_agrupada": "health_beauty",
        "estado_cliente_agrupado": "SP",
        "mismo_estado": 1,
        "distancia_km": 65.0,
        "peso_total_g": 450.0,
        "tasa_insatisfaccion_vendedor": 0.14,
    },
    "Retraso Logístico Crítico (+9 días, multi-ítem)": {
        "dias_entrega_estimada": 20.0,
        "dias_retraso": 9.0,
        "horas_aprobacion": 24.0,
        "dias_despacho_carrier": 6.5,
        "num_items": 3,
        "num_vendedores": 2,
        "precio_total": 340.0,
        "flete_total": 68.0,
        "num_cuotas": 6,
        "metodo_pago_principal": "boleto",
        "categoria_agrupada": "furniture_decor",
        "estado_cliente_agrupado": "RJ",
        "mismo_estado": 0,
        "distancia_km": 920.0,
        "peso_total_g": 4800.0,
        "tasa_insatisfaccion_vendedor": 0.36,
    },
    "Riesgo Moderado (Entrega justa, flete elevado)": {
        "dias_entrega_estimada": 18.0,
        "dias_retraso": 1.5,
        "horas_aprobacion": 8.0,
        "dias_despacho_carrier": 3.5,
        "num_items": 2,
        "num_vendedores": 1,
        "precio_total": 95.0,
        "flete_total": 42.0,
        "num_cuotas": 3,
        "metodo_pago_principal": "credit_card",
        "categoria_agrupada": "bed_bath_table",
        "estado_cliente_agrupado": "BA",
        "mismo_estado": 0,
        "distancia_km": 1450.0,
        "peso_total_g": 1800.0,
        "tasa_insatisfaccion_vendedor": 0.25,
    },
}


@st.cache_resource
def load_artifacts():
    models_dir = BASE_DIR / "models"
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    lr_model = joblib.load(models_dir / "logistic_regression.joblib")
    xgb_model = joblib.load(models_dir / "xgboost_model.joblib")

    ckpt = torch.load(models_dir / "mlp_pytorch.pt", map_location="cpu", weights_only=True)
    mlp_model = TabularRiskMLP(
        input_dim=ckpt["input_dim"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    )
    mlp_model.load_state_dict(ckpt["state_dict"])
    mlp_model.eval()

    with open(models_dir / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(models_dir / "eda_summary.json", "r", encoding="utf-8") as f:
        eda_summary = json.load(f)

    audit_path = BASE_DIR / "data" / "processed" / "data_audit.json"
    if audit_path.exists():
        with open(audit_path, "r", encoding="utf-8") as f:
            data_audit = json.load(f)
    else:
        data_audit = {}

    test_sample = pd.read_parquet(models_dir / "test_sample_cases.parquet")
    return preprocessor, lr_model, xgb_model, mlp_model, metadata, eda_summary, data_audit, test_sample


def predict_all_models(input_df: pd.DataFrame, preprocessor, lr_model, xgb_model, mlp_model) -> dict[str, float]:
    X_proc = preprocessor.transform(input_df)
    p_lr = float(lr_model.predict_proba(X_proc)[0, 1])
    p_xgb = float(xgb_model.predict_proba(X_proc)[0, 1])
    with torch.no_grad():
        logits = mlp_model(torch.tensor(X_proc, dtype=torch.float32))
        p_mlp = float(torch.sigmoid(logits).item())
    return {
        "Regresión Logística": p_lr,
        "XGBoost": p_xgb,
        "Red Neuronal MLP (PyTorch)": p_mlp,
    }


def main():
    (
        preprocessor,
        lr_model,
        xgb_model,
        mlp_model,
        metadata,
        eda_summary,
        data_audit,
        test_sample,
    ) = load_artifacts()

    # Sidebar institucional y selector de escenarios
    with st.sidebar:
        st.markdown("### 🎓 CUN — Especialización en IA")
        st.caption("**Proyecto Integrador ACA 1**  \nAsignatura: Aprendizaje Automático  \nDocente: Hamilton Rivera Flor")
        st.divider()
        st.markdown("**Integrantes del Equipo**")
        st.markdown("- Nicols Ernesto Caballero Modera\n- Paola Andrea Castillo Ruiz")
        st.divider()
        st.markdown("**Escenario Rápido de Simulación**")
        selected_scenario = st.selectbox(
            "Cargar perfil de pedido:",
            list(SCENARIOS.keys()),
            index=2,
            help="Permite cargar casos predefinidos para observar el cambio instantáneo en los 3 modelos.",
        )
        st.divider()
        st.markdown("**Resumen Técnico**")
        st.caption(
            f"- Tablas Olist integradas: **9**\n"
            f"- Pedidos modelados: **{sum(metadata['split_sizes'].values()):,}**\n"
            f"- Variables codificadas: **{metadata['n_features_encoded']}**\n"
            f"- Modelo campeón: **{metadata['champion_model']}**"
        )

    # Encabezado principal
    st.markdown(
        """
        <div class="hero-card">
            <h1>Monitor Predictivo de Insatisfacción en E-Commerce (Olist)</h1>
            <p>Sistema de analítica predictiva multi-tabla para anticipar reseñas negativas (Review Score ≤ 3) y activar campañas preventivas de retención CRM mediante comparación en vivo de Regresión Logística, XGBoost y Red Neuronal MLP (PyTorch).</p>
            <div class="badge-row">
                <span class="badge">9 Tablas Relacionales Olist</span>
                <span class="badge">95,824 Pedidos Entregados</span>
                <span class="badge">3 Modelos en Tiempo Real</span>
                <span class="badge">Zero Data Leakage</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_sim, tab_eval, tab_cases, tab_eda = st.tabs(
        [
            "🎯 Simulador en Tiempo Real",
            "📈 Comparativa de Modelos & ROI",
            "🔎 Explorador de Casos Reales (Test)",
            "🗂️ Arquitectura de Datos & EDA",
        ]
    )

    # =========================================================================
    # TAB 1: SIMULADOR INTERACTIVO EN TIEMPO REAL
    # =========================================================================
    with tab_sim:
        defaults = metadata["numeric_defaults"]
        preset = SCENARIOS[selected_scenario] or {}

        def val(key, fallback):
            return preset.get(key, fallback)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("#### 🚚 Logística y Entrega")
            dias_estimada = st.slider(
                "Días de entrega estimados al comprar",
                min_value=3.0,
                max_value=60.0,
                value=float(val("dias_entrega_estimada", 22.0)),
                step=1.0,
            )
            dias_retraso = st.slider(
                "Desviación vs. fecha prometida (días)",
                min_value=-20.0,
                max_value=30.0,
                value=float(val("dias_retraso", 0.0)),
                step=0.5,
                help="Negativo = llegó antes de lo prometido; positivo = retraso.",
            )
            dias_despacho = st.slider(
                "Días hasta entrega a transportadora",
                min_value=0.5,
                max_value=15.0,
                value=float(val("dias_despacho_carrier", 2.5)),
                step=0.5,
            )
            horas_aprobacion = st.slider(
                "Horas de aprobación del pago",
                min_value=0.0,
                max_value=72.0,
                value=float(val("horas_aprobacion", 4.0)),
                step=1.0,
            )

        with c2:
            st.markdown("#### 🛒 Carrito y Pagos")
            num_items = st.number_input(
                "Número de ítems en el pedido",
                min_value=1,
                max_value=15,
                value=int(val("num_items", 1)),
                step=1,
            )
            num_vendedores = st.number_input(
                "Número de vendedores involucrados",
                min_value=1,
                max_value=5,
                value=int(val("num_vendedores", 1)),
                step=1,
            )
            precio_total = st.number_input(
                "Valor total de productos (R$)",
                min_value=10.0,
                max_value=5000.0,
                value=float(val("precio_total", 120.0)),
                step=10.0,
            )
            flete_total = st.number_input(
                "Valor del flete (R$)",
                min_value=0.0,
                max_value=500.0,
                value=float(val("flete_total", 18.0)),
                step=2.0,
            )
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                num_cuotas = st.slider(
                    "Cuotas de pago",
                    min_value=1,
                    max_value=12,
                    value=int(val("num_cuotas", 2)),
                )
            with col_p2:
                pay_opts = metadata["categorical_options"]["metodo_pago_principal"]
                pay_def = val("metodo_pago_principal", "credit_card")
                metodo_pago = st.selectbox(
                    "Medio de pago",
                    pay_opts,
                    index=pay_opts.index(pay_def) if pay_def in pay_opts else 0,
                )

        with c3:
            st.markdown("#### 📦 Catálogo, Geografía y Vendedor")
            cat_opts = metadata["categorical_options"]["categoria_agrupada"]
            cat_def = val("categoria_agrupada", "bed_bath_table")
            categoria = st.selectbox(
                "Categoría principal",
                cat_opts,
                index=cat_opts.index(cat_def) if cat_def in cat_opts else 0,
            )
            state_opts = metadata["categorical_options"]["estado_cliente_agrupado"]
            state_def = val("estado_cliente_agrupado", "SP")
            estado_cliente = st.selectbox(
                "Estado del cliente",
                state_opts,
                index=state_opts.index(state_def) if state_def in state_opts else 0,
            )
            distancia_km = st.slider(
                "Distancia Haversine vendedor-cliente (km)",
                min_value=5.0,
                max_value=3200.0,
                value=float(val("distancia_km", 420.0)),
                step=25.0,
            )
            peso_g = st.number_input(
                "Peso total del paquete (gramos)",
                min_value=50.0,
                max_value=30000.0,
                value=float(val("peso_total_g", 800.0)),
                step=100.0,
            )
            tasa_vendedor = st.slider(
                "Tasa histórica de insatisfacción del vendedor",
                min_value=0.05,
                max_value=0.60,
                value=float(val("tasa_insatisfaccion_vendedor", 0.21)),
                step=0.01,
            )
            mismo_estado = 1 if st.checkbox("Vendedor y cliente en el mismo estado", value=bool(val("mismo_estado", 0))) else 0

        # Derivar features consistentes con el pipeline de entrenamiento
        dias_entrega_real = max(1.0, dias_estimada + dias_retraso)
        es_tardio = 1 if dias_retraso > 0 else 0
        dias_transito = max(0.2, dias_entrega_real - dias_despacho)
        ratio_entrega_estimada = dias_entrega_real / (dias_estimada + 0.5)
        ratio_flete_precio = min(5.0, flete_total / (precio_total + 1.0))
        pago_total = precio_total + flete_total

        row = {col: defaults[col] for col in metadata["numeric_features"]}
        row.update(
            {
                "dias_entrega_real": dias_entrega_real,
                "dias_entrega_estimada": dias_estimada,
                "dias_retraso": dias_retraso,
                "es_tardio": es_tardio,
                "ratio_entrega_estimada": ratio_entrega_estimada,
                "horas_aprobacion": horas_aprobacion,
                "dias_despacho_carrier": dias_despacho,
                "dias_transito": dias_transito,
                "num_items": num_items,
                "num_productos_unicos": min(num_items, max(1, num_vendedores)),
                "num_vendedores": min(num_items, num_vendedores),
                "precio_total": precio_total,
                "flete_total": flete_total,
                "ratio_flete_precio": ratio_flete_precio,
                "precio_promedio_item": precio_total / max(num_items, 1),
                "pago_total": pago_total,
                "num_cuotas": num_cuotas,
                "num_pagos": 1,
                "peso_total_g": peso_g,
                "volumen_total_cm3": max(500.0, peso_g * 6.5),
                "distancia_km": distancia_km,
                "mismo_estado": mismo_estado,
                "tasa_insatisfaccion_vendedor": tasa_vendedor,
                "categoria_agrupada": categoria,
                "estado_cliente_agrupado": estado_cliente,
                "metodo_pago_principal": metodo_pago,
            }
        )
        input_df = pd.DataFrame([row])
        probs = predict_all_models(input_df, preprocessor, lr_model, xgb_model, mlp_model)

        st.divider()
        st.markdown("### ⚡ Resultado de Inferencia Comparativa (3 Modelos en Vivo)")

        champ_name = metadata["champion_model"]
        champ_prob = probs[champ_name]
        champ_thr = metadata["metrics_test"][champ_name]["threshold"]

        if champ_prob >= max(champ_thr, 0.65):
            st.markdown(
                f"""
                <div class="risk-high">
                    <strong>🔴 ALERTA DE RIESGO ALTO ({champ_prob*100:.1f}% según {champ_name})</strong><br/>
                    Probabilidad elevada de calificación negativa (Review Score ≤ 3). <strong>Acción CRM recomendada:</strong>
                    activar contacto proactivo inmediato antes de enviar la encuesta, emitir disculpa personalizada y ofrecer bono de retención de R$ 15.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif champ_prob >= champ_thr * 0.85:
            st.markdown(
                f"""
                <div class="risk-med">
                    <strong>🟠 RIESGO MODERADO ({champ_prob*100:.1f}% según {champ_name})</strong><br/>
                    El pedido presenta señales de fricción operativa. <strong>Acción CRM recomendada:</strong>
                    enviar seguimiento automatizado de verificación de estado del producto y canal rápido de soporte postventa.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="risk-low">
                    <strong>🟢 RIESGO BAJO ({champ_prob*100:.1f}% según {champ_name})</strong><br/>
                    Alta probabilidad de experiencia satisfactoria (Review Score 4–5). <strong>Acción CRM recomendada:</strong>
                    mantener flujo estándar de encuesta y activar programa de referidos o venta cruzada.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")
        mcols = st.columns(3)
        colors_map = {
            "Regresión Logística": "#64748B",
            "XGBoost": "#0F766E",
            "Red Neuronal MLP (PyTorch)": "#2563EB",
        }
        for col, (m_name, p) in zip(mcols, probs.items()):
            thr = metadata["metrics_test"][m_name]["threshold"]
            verdict = "⚠️ Insatisfecho (1)" if p >= thr else "✅ Satisfecho (0)"
            badge = " · CAMPEÓN" if m_name == champ_name else ""
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card" style="border-top: 4px solid {colors_map[m_name]};">
                        <div class="kpi-label">{m_name}{badge}</div>
                        <div class="kpi-value">{p*100:.1f}%</div>
                        <div class="kpi-sub">Veredicto: <strong>{verdict}</strong> (umbral {thr:.2f})</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Gráfico de barras comparativo + factores clave del escenario
        g1, g2 = st.columns([1.35, 1])
        with g1:
            fig_bar = go.Figure()
            names_list = list(probs.keys())
            vals_pct = [probs[k] * 100 for k in names_list]
            thrs_pct = [metadata["metrics_test"][k]["threshold"] * 100 for k in names_list]
            fig_bar.add_trace(
                go.Bar(
                    x=names_list,
                    y=vals_pct,
                    marker_color=[colors_map[k] for k in names_list],
                    text=[f"{v:.1f}%" for v in vals_pct],
                    textposition="outside",
                    name="Probabilidad predicha (%)",
                )
            )
            fig_bar.add_trace(
                go.Scatter(
                    x=names_list,
                    y=thrs_pct,
                    mode="markers+lines",
                    marker=dict(size=10, color="#DC2626", symbol="diamond"),
                    line=dict(color="#DC2626", dash="dash"),
                    name="Umbral de decisión (Validación)",
                )
            )
            fig_bar.update_layout(
                title="Probabilidad de Insatisfacción vs. Umbral por Modelo",
                yaxis=dict(range=[0, 108], title="Probabilidad (%)"),
                height=340,
                margin=dict(t=45, b=20, l=20, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0.1),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with g2:
            st.markdown("#### 🔍 Diagnóstico Operativo del Pedido")
            signals = []
            if dias_retraso > 3:
                signals.append(f"🔴 **Retraso severo (+{dias_retraso:.1f} días):** principal detonante de calificación baja.")
            elif dias_retraso > 0:
                signals.append(f"🟠 **Entrega tardía (+{dias_retraso:.1f} días):** incrementa el riesgo frente al promedio.")
            else:
                signals.append(f"🟢 **Cumplimiento de plazo ({dias_retraso:.1f} días):** reduce significativamente el riesgo.")

            if num_items >= 2 or num_vendedores >= 2:
                signals.append(f"🟠 **Pedido complejo ({num_items} ítems, {num_vendedores} vendedor/es):** mayor riesgo de entregas parciales.")
            if ratio_flete_precio >= 0.30:
                signals.append(f"🟠 **Flete elevado ({ratio_flete_precio*100:.0f}% del precio):** aumenta la sensibilidad del comprador.")
            if tasa_vendedor >= 0.28:
                signals.append(f"🔴 **Vendedor con historial riesgoso ({tasa_vendedor*100:.0f}%):** requiere monitoreo de calidad.")
            else:
                signals.append(f"🟢 **Reputación del vendedor estable ({tasa_vendedor*100:.0f}%).**")

            for s in signals:
                st.markdown(f"- {s}")
            st.info(
                f"Tiempo total estimado de ciclo: **{dias_entrega_real:.1f} días** "
                f"(despacho: {dias_despacho:.1f} d + tránsito: {dias_transito:.1f} d)."
            )

    # =========================================================================
    # TAB 2: EVALUACIÓN COMPARATIVA & IMPACTO DE NEGOCIO
    # =========================================================================
    with tab_eval:
        m_test = metadata["metrics_test"]
        champ = m_test[metadata["champion_model"]]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Campeón (ROC-AUC Test)", f"{champ['roc_auc']:.4f}", metadata["champion_model"])
        k2.metric("PR-AUC (Test)", f"{champ['pr_auc']:.4f}", f"Base: 0.2104 ({champ['pr_auc']/0.2104:.2f}x)")
        k3.metric("Precision en Top 10%", f"{champ['precision_top10']*100:.1f}%", f"Lift: {champ['lift_top10']:.2f}x")
        k4.metric("Ahorro CRM / 10k pedidos", f"R$ {champ['ahorro_neto_10k_brl']:,.0f}", "Política Top 10% riesgo")

        st.markdown("#### Tabla Comparativa Completa (Conjunto de Prueba Sellado — 14,374 Pedidos)")
        rows_tbl = []
        for m_name, v in m_test.items():
            rows_tbl.append(
                {
                    "Modelo": m_name,
                    "Familia": "Lineal" if "Logística" in m_name else ("Ensamble GBDT" if "XGBoost" in m_name else "Deep Learning"),
                    "ROC-AUC": v["roc_auc"],
                    "PR-AUC": v["pr_auc"],
                    "F1-Score": v["f1"],
                    "Precision": v["precision"],
                    "Recall": v["recall"],
                    "Prec@10%": f"{v['precision_top10']*100:.1f}%",
                    "Lift@10%": f"{v['lift_top10']:.2f}x",
                    "Brier": v["brier"],
                    "Train (s)": v["train_seconds"],
                    "Infer. 1k (ms)": v["infer_ms_1k"],
                }
            )
        st.dataframe(pd.DataFrame(rows_tbl), use_container_width=True, hide_index=True)

        col_roc, col_pr = st.columns(2)
        with col_roc:
            fig_roc = go.Figure()
            for name, cdata in metadata["curves_test"].items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=cdata["fpr"],
                        y=cdata["tpr"],
                        mode="lines",
                        name=f"{name} ({m_test[name]['roc_auc']:.4f})",
                        line=dict(width=2.8 if name == "XGBoost" else 2.2, color=colors_map[name]),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar (0.500)", line=dict(dash="dash", color="#94A3B8"))
            )
            fig_roc.update_layout(
                title="Curva ROC Comparativa (Test)",
                xaxis_title="FPR",
                yaxis_title="TPR (Recall)",
                height=380,
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with col_pr:
            fig_pr = go.Figure()
            for name, cdata in metadata["curves_test"].items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=cdata["recall"],
                        y=cdata["precision"],
                        mode="lines",
                        name=f"{name} ({m_test[name]['pr_auc']:.4f})",
                        line=dict(width=2.8 if name == "XGBoost" else 2.2, color=colors_map[name]),
                    )
                )
            fig_pr.add_hline(y=0.2104, line_dash="dash", line_color="#94A3B8", annotation_text="Base (21.0%)")
            fig_pr.update_layout(
                title="Curva Precision-Recall (Test)",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=380,
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_pr, use_container_width=True)

        col_nn, col_imp = st.columns(2)
        with col_nn:
            hist = metadata["mlp_history"]
            fig_nn = go.Figure()
            fig_nn.add_trace(go.Scatter(x=hist["epoch"], y=hist["train_loss"], mode="lines+markers", name="Train Loss", line=dict(color="#1D4ED8")))
            fig_nn.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_loss"], mode="lines+markers", name="Val Loss", line=dict(color="#DC2626")))
            fig_nn.update_layout(
                title="Convergencia Red Neuronal PyTorch MLP (Early Stopping)",
                xaxis_title="Época",
                yaxis_title="BCEWithLogitsLoss",
                height=360,
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_nn, use_container_width=True)

        with col_imp:
            imp_df = pd.DataFrame(metadata["top_xgb_features"]).head(10).iloc[::-1]
            imp_df["label"] = (
                imp_df["feature"]
                .str.replace("num__", "", regex=False)
                .str.replace("cat__", "", regex=False)
                .str.replace("_", " ", regex=False)
            )
            imp_df["pct"] = imp_df["importance"] * 100
            fig_imp = px.bar(
                imp_df,
                x="pct",
                y="label",
                orientation="h",
                title="Top 10 Drivers Predictivos (XGBoost Gain %)",
                color_discrete_sequence=["#0F766E"],
            )
            fig_imp.update_layout(xaxis_title="Importancia (%)", yaxis_title="", height=360)
            st.plotly_chart(fig_imp, use_container_width=True)

        st.divider()
        st.markdown("#### 💰 Simulador de Retorno Económico CRM (Política de Intervención Top 10% Riesgo)")
        s1, s2, s3 = st.columns(3)
        costo_contacto = s1.slider("Costo de acción preventiva / cupón (R$)", 5.0, 40.0, 15.0, 1.0)
        clv_en_riesgo = s2.slider("Pérdida CLV esperada si hay fuga (R$)", 50.0, 300.0, 120.0, 10.0)
        tasa_recup = s3.slider("Efectividad de recuperación CRM (%)", 15, 65, 35, 5) / 100.0

        roi_rows = []
        for m_name, v in m_test.items():
            # Sobre 10,000 pedidos -> 1,000 alertas en Top 10%
            tp_10k = 1000.0 * v["precision_top10"]
            fp_10k = 1000.0 - tp_10k
            valor_rec = tp_10k * clv_en_riesgo * tasa_recup
            costo_tot = 1000.0 * costo_contacto
            ahorro_neto = valor_rec - costo_tot
            roi_pct = (ahorro_neto / max(costo_tot, 1.0)) * 100.0
            roi_rows.append(
                {
                    "Modelo": m_name,
                    "Alertas / 10k": 1000,
                    "Insatisfechos Capturados (TP)": int(round(tp_10k)),
                    "Falsas Alertas (FP)": int(round(fp_10k)),
                    "Valor CLV Recuperado (R$)": f"R$ {valor_rec:,.0f}",
                    "Costo Campaña (R$)": f"R$ {costo_tot:,.0f}",
                    "Ahorro Neto (R$)": f"R$ {ahorro_neto:,.0f}",
                    "ROI Campaña": f"{roi_pct:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(roi_rows), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: EXPLORADOR DE CASOS REALES DEL CONJUNTO DE PRUEBA
    # =========================================================================
    with tab_cases:
        st.markdown("#### Verificación sobre Pedidos Reales del Conjunto de Prueba (Nunca Vistos en Entrenamiento)")
        f1, f2 = st.columns([1, 2])
        filtro = f1.radio("Filtrar pedidos reales por desenlace:", ["Todos (400)", "Insatisfechos reales (Score 1-3)", "Satisfechos reales (Score 4-5)"])
        sub = test_sample.copy()
        if "Insatisfechos" in filtro:
            sub = sub[sub["insatisfecho"] == 1].reset_index(drop=True)
        elif "Satisfechos" in filtro:
            sub = sub[sub["insatisfecho"] == 0].reset_index(drop=True)

        idx = f2.slider("Seleccionar índice de pedido real:", 0, len(sub) - 1, 0)
        case = sub.iloc[idx]

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Review Score Real", f"{int(case['review_score'])} / 5", "Insatisfecho" if case["insatisfecho"] == 1 else "Satisfecho")
        r2.metric("Prob. Regresión Logística", f"{case['prob_lr']*100:.1f}%")
        r3.metric("Prob. XGBoost (Campeón)", f"{case['prob_xgb']*100:.1f}%")
        r4.metric("Prob. Red Neuronal MLP", f"{case['prob_mlp']*100:.1f}%")

        st.markdown(f"**ID del pedido:** `{case['order_id']}`")
        detail_cols = [
            "dias_entrega_real",
            "dias_entrega_estimada",
            "dias_retraso",
            "num_items",
            "precio_total",
            "flete_total",
            "distancia_km",
            "categoria_agrupada",
            "estado_cliente_agrupado",
            "metodo_pago_principal",
            "tasa_insatisfaccion_vendedor",
        ]
        st.dataframe(pd.DataFrame([case[detail_cols]]), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 4: ARQUITECTURA DE DATOS Y EDA MULTI-TABLA
    # =========================================================================
    with tab_eda:
        st.markdown("#### Integración Multi-Fuente (9 Tablas Relacionales de Olist — 1.55M Registros Brutos)")
        if data_audit and "auditoria_tablas" in data_audit:
            aud_df = pd.DataFrame.from_dict(data_audit["auditoria_tablas"], orient="index").reset_index(names="Tabla")
            st.dataframe(aud_df, use_container_width=True, hide_index=True)

        e1, e2 = st.columns(2)
        with e1:
            delay_df = pd.DataFrame(eda_summary["retraso_vs_insatisfaccion"])
            fig_del = px.bar(
                delay_df,
                x="dias_retraso",
                y="tasa_insatisfaccion",
                text="tasa_insatisfaccion",
                title="Tasa de Insatisfacción (%) por Desviación de Entrega",
                color="tasa_insatisfaccion",
                color_continuous_scale="RdYlGn_r",
            )
            fig_del.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_del.update_layout(xaxis_title="Rango de Desviación (días)", yaxis_title="Insatisfacción (%)", yaxis_range=[0, 102], coloraxis_showscale=False, height=380)
            st.plotly_chart(fig_del, use_container_width=True)

        with e2:
            cat_df = pd.DataFrame(eda_summary["categoria_vs_insatisfaccion"]).head(12).iloc[::-1]
            fig_cat = px.bar(
                cat_df,
                x="tasa_insatisfaccion",
                y="categoria_agrupada",
                orientation="h",
                text="tasa_insatisfaccion",
                title="Top 12 Categorías con Mayor Tasa de Insatisfacción (%)",
                color_discrete_sequence=["#2563EB"],
            )
            fig_cat.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_cat.update_layout(xaxis_title="Insatisfacción (%)", yaxis_title="", xaxis_range=[0, 32], height=380)
            st.plotly_chart(fig_cat, use_container_width=True)


if __name__ == "__main__":
    main()
