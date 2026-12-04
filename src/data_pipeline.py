"""
Pipeline de integración multi-tabla, limpieza y generación de características
para el dataset Brazilian E-Commerce Public Dataset by Olist (9 tablas).

Proyecto Integrador ACA 1 - Aprendizaje Automático (CUN)
Integrantes: Nicols Ernesto Caballero Modera & Paola Andrea Castillo Ruiz
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "products": "olist_products_dataset.csv",
    "categories": "product_category_name_translation.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}

TOP_CATEGORIES_N = 15
TOP_STATES_N = 8


def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Calcula la distancia geodésica Haversine en kilómetros de forma vectorizada."""
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r * c


def load_raw_tables(raw_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Carga las 9 tablas CSV de Olist y registra estadísticas de volumen y nulos."""
    tables: dict[str, pd.DataFrame] = {}
    audit: dict[str, dict] = {}
    for key, filename in RAW_FILES.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"No se encontró la tabla requerida: {path}")
        df = pd.read_csv(path)
        tables[key] = df
        audit[key] = {
            "archivo": filename,
            "filas": int(df.shape[0]),
            "columnas": int(df.shape[1]),
            "nulos_totales": int(df.isna().sum().sum()),
            "pct_celdas_nulas": round(float(df.isna().mean().mean() * 100), 2),
        }
    return tables, audit


def build_clean_geolocation(geo_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Filtra coordenadas fuera de Brasil y obtiene el centroide mediano por prefijo postal."""
    n_raw = len(geo_df)
    valid_mask = (
        geo_df["geolocation_lat"].between(-34.0, 6.0)
        & geo_df["geolocation_lng"].between(-74.0, -34.0)
    )
    geo_valid = geo_df.loc[valid_mask].copy()
    n_outliers = int(n_raw - len(geo_valid))
    geo_agg = (
        geo_valid.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"))
    )
    stats = {
        "registros_geo_brutos": int(n_raw),
        "coordenadas_atipicas_eliminadas": n_outliers,
        "prefijos_postales_unicos": int(len(geo_agg)),
    }
    return geo_agg, stats


def build_integrated_dataset(raw_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    """
    Integra las 9 tablas relacionales de Olist a nivel de pedido entregado,
    genera variables operativas, geoespaciales, comerciales y de catálogo,
    y guarda el dataset maestro y el reporte de auditoría.
    """
    tables, table_audit = load_raw_tables(raw_dir)
    geo_agg, geo_stats = build_clean_geolocation(tables["geolocation"])

    # 1. Pedidos entregados con fechas válidas
    orders = tables["orders"].copy()
    date_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in date_cols:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

    n_orders_raw = len(orders)
    orders = orders.loc[orders["order_status"] == "delivered"].copy()
    orders = orders.dropna(
        subset=[
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    ).copy()
    n_orders_delivered = len(orders)

    # 2. Variable objetivo a partir de reviews (sin usar texto ni timestamps de review como features)
    reviews = tables["reviews"].copy()
    reviews["review_creation_date"] = pd.to_datetime(
        reviews["review_creation_date"], errors="coerce"
    )
    reviews = reviews.sort_values("review_creation_date").drop_duplicates(
        subset=["order_id"], keep="first"
    )
    reviews_target = reviews[["order_id", "review_score"]].copy()
    reviews_target["insatisfecho"] = (reviews_target["review_score"] <= 3).astype(int)

    # 3. Clientes + geolocalización cliente
    customers = tables["customers"][
        ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_state"]
    ].merge(
        geo_agg.rename(
            columns={
                "geolocation_zip_code_prefix": "customer_zip_code_prefix",
                "lat": "cust_lat",
                "lng": "cust_lng",
            }
        ),
        on="customer_zip_code_prefix",
        how="left",
    )

    # 4. Vendedores + geolocalización vendedor
    sellers = tables["sellers"][
        ["seller_id", "seller_zip_code_prefix", "seller_state"]
    ].merge(
        geo_agg.rename(
            columns={
                "geolocation_zip_code_prefix": "seller_zip_code_prefix",
                "lat": "sell_lat",
                "lng": "sell_lng",
            }
        ),
        on="seller_zip_code_prefix",
        how="left",
    )

    # 5. Productos + traducción de categorías al inglés
    products = tables["products"].merge(
        tables["categories"], on="product_category_name", how="left"
    )
    products["categoria_en"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )
    products["product_volume_cm3"] = (
        products["product_length_cm"]
        * products["product_height_cm"]
        * products["product_width_cm"]
    )

    # 6. Items enriquecidos con producto y vendedor
    items = (
        tables["items"]
        .merge(
            products[
                [
                    "product_id",
                    "categoria_en",
                    "product_weight_g",
                    "product_volume_cm3",
                    "product_photos_qty",
                    "product_description_lenght",
                ]
            ],
            on="product_id",
            how="left",
        )
        .merge(sellers, on="seller_id", how="left")
    )

    # Determinar el ítem de mayor valor por pedido (categoría y vendedor principal)
    items_sorted = items.sort_values(["order_id", "price"], ascending=[True, False])
    principal_item = items_sorted.drop_duplicates(subset=["order_id"], keep="first")[
        ["order_id", "categoria_en", "seller_id", "seller_state", "sell_lat", "sell_lng"]
    ].rename(
        columns={
            "categoria_en": "categoria_principal",
            "seller_id": "seller_id_principal",
            "seller_state": "estado_vendedor",
        }
    )

    items_agg = (
        items.groupby("order_id", as_index=False)
        .agg(
            num_items=("order_item_id", "count"),
            num_productos_unicos=("product_id", "nunique"),
            num_vendedores=("seller_id", "nunique"),
            precio_total=("price", "sum"),
            flete_total=("freight_value", "sum"),
            peso_total_g=("product_weight_g", "sum"),
            volumen_total_cm3=("product_volume_cm3", "sum"),
            fotos_promedio=("product_photos_qty", "mean"),
            longitud_descripcion=("product_description_lenght", "mean"),
        )
        .merge(principal_item, on="order_id", how="left")
    )

    # 7. Pagos agregados a nivel de pedido
    payments = tables["payments"].copy()
    pay_principal = (
        payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
        .drop_duplicates(subset=["order_id"], keep="first")[["order_id", "payment_type"]]
        .rename(columns={"payment_type": "metodo_pago_principal"})
    )
    pay_agg = (
        payments.groupby("order_id", as_index=False)
        .agg(
            pago_total=("payment_value", "sum"),
            num_cuotas=("payment_installments", "max"),
            num_pagos=("payment_sequential", "count"),
        )
        .merge(pay_principal, on="order_id", how="left")
    )

    # 8. Unión integral multi-tabla
    df = (
        orders.merge(reviews_target, on="order_id", how="inner")
        .merge(customers, on="customer_id", how="left")
        .merge(items_agg, on="order_id", how="inner")
        .merge(pay_agg, on="order_id", how="left")
    )

    # 9. Ingeniería de características logísticas, temporales, comerciales y geoespaciales
    df["dias_entrega_real"] = (
        (df["order_delivered_customer_date"] - df["order_purchase_timestamp"]).dt.total_seconds()
        / 86400.0
    )
    df["dias_entrega_estimada"] = (
        (df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]).dt.total_seconds()
        / 86400.0
    )
    df["dias_retraso"] = (
        (df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]).dt.total_seconds()
        / 86400.0
    )
    df["horas_aprobacion"] = (
        (df["order_approved_at"] - df["order_purchase_timestamp"]).dt.total_seconds() / 3600.0
    )
    df["dias_despacho_carrier"] = (
        (df["order_delivered_carrier_date"] - df["order_purchase_timestamp"]).dt.total_seconds()
        / 86400.0
    )
    df["dias_transito"] = (
        (df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]).dt.total_seconds()
        / 86400.0
    )

    # Corrección de valores físicamente imposibles / atípicos extremos
    df["dias_entrega_real"] = df["dias_entrega_real"].clip(lower=0.0, upper=180.0)
    df["dias_entrega_estimada"] = df["dias_entrega_estimada"].clip(lower=1.0, upper=180.0)
    df["dias_retraso"] = df["dias_retraso"].clip(lower=-60.0, upper=120.0)
    df["horas_aprobacion"] = df["horas_aprobacion"].clip(lower=0.0, upper=240.0)
    df["dias_despacho_carrier"] = df["dias_despacho_carrier"].clip(lower=0.0, upper=90.0)
    df["dias_transito"] = df["dias_transito"].clip(lower=0.0, upper=150.0)

    df["es_tardio"] = (df["dias_retraso"] > 0).astype(int)
    df["ratio_entrega_estimada"] = df["dias_entrega_real"] / (df["dias_entrega_estimada"] + 0.5)
    df["ratio_flete_precio"] = (df["flete_total"] / (df["precio_total"] + 1.0)).clip(0.0, 5.0)
    df["precio_promedio_item"] = df["precio_total"] / df["num_items"].clip(lower=1)
    df["mismo_estado"] = (df["customer_state"] == df["estado_vendedor"]).astype(int)

    # Distancia geodésica cliente-vendedor (Haversine)
    df["distancia_km"] = haversine_km(
        df["cust_lat"].to_numpy(),
        df["cust_lng"].to_numpy(),
        df["sell_lat"].to_numpy(),
        df["sell_lng"].to_numpy(),
    )
    df["distancia_km"] = df["distancia_km"].clip(lower=0.0, upper=4500.0)

    # Señales temporales de compra
    df["mes_compra"] = df["order_purchase_timestamp"].dt.month
    df["dia_semana_compra"] = df["order_purchase_timestamp"].dt.day_of_week
    df["hora_compra"] = df["order_purchase_timestamp"].dt.hour
    df["es_fin_de_semana"] = (df["dia_semana_compra"] >= 5).astype(int)

    # Reducción controlada de alta cardinalidad en categorías y estados
    top_cats = df["categoria_principal"].value_counts().nlargest(TOP_CATEGORIES_N).index.tolist()
    df["categoria_agrupada"] = np.where(
        df["categoria_principal"].isin(top_cats), df["categoria_principal"], "other"
    )
    top_states = df["customer_state"].value_counts().nlargest(TOP_STATES_N).index.tolist()
    df["estado_cliente_agrupado"] = np.where(
        df["customer_state"].isin(top_states), df["customer_state"], "OTHER"
    )
    df["metodo_pago_principal"] = df["metodo_pago_principal"].fillna("credit_card")

    # Selección final de columnas limpias (sin fuga de datos)
    keep_cols = [
        "order_id",
        "order_purchase_timestamp",
        "seller_id_principal",
        "review_score",
        "insatisfecho",
        # Logística y tiempos
        "dias_entrega_real",
        "dias_entrega_estimada",
        "dias_retraso",
        "es_tardio",
        "ratio_entrega_estimada",
        "horas_aprobacion",
        "dias_despacho_carrier",
        "dias_transito",
        # Comercial y carrito
        "num_items",
        "num_productos_unicos",
        "num_vendedores",
        "precio_total",
        "flete_total",
        "ratio_flete_precio",
        "precio_promedio_item",
        "pago_total",
        "num_cuotas",
        "num_pagos",
        # Producto y catálogo
        "peso_total_g",
        "volumen_total_cm3",
        "fotos_promedio",
        "longitud_descripcion",
        # Geografía y tiempo
        "distancia_km",
        "mismo_estado",
        "mes_compra",
        "dia_semana_compra",
        "hora_compra",
        "es_fin_de_semana",
        # Categóricas
        "categoria_agrupada",
        "estado_cliente_agrupado",
        "metodo_pago_principal",
    ]
    df_final = df[keep_cols].sort_values("order_purchase_timestamp").reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "olist_master_dataset.parquet"
    df_final.to_parquet(parquet_path, index=False)

    summary = {
        "tablas_integradas": len(RAW_FILES),
        "registros_totales_brutos": int(sum(v["filas"] for v in table_audit.values())),
        "auditoria_tablas": table_audit,
        "geolocalizacion": geo_stats,
        "pedidos_brutos": int(n_orders_raw),
        "pedidos_entregados_validos": int(n_orders_delivered),
        "pedidos_dataset_maestro": int(len(df_final)),
        "tasa_insatisfaccion_pct": round(float(df_final["insatisfecho"].mean() * 100), 2),
        "distribucion_review_score": {
            str(k): int(v)
            for k, v in df_final["review_score"].value_counts().sort_index().items()
        },
        "tasa_entrega_tardia_pct": round(float(df_final["es_tardio"].mean() * 100), 2),
        "insatisfaccion_a_tiempo_pct": round(
            float(df_final.loc[df_final["es_tardio"] == 0, "insatisfecho"].mean() * 100), 2
        ),
        "insatisfaccion_tardia_pct": round(
            float(df_final.loc[df_final["es_tardio"] == 1, "insatisfecho"].mean() * 100), 2
        ),
        "top_categorias": top_cats,
        "top_estados": top_states,
        "nulos_restantes_pre_imputacion": {
            col: int(df_final[col].isna().sum())
            for col in df_final.columns
            if df_final[col].isna().sum() > 0
        },
    }
    with open(out_dir / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return df_final, summary


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    df_out, audit_summary = build_integrated_dataset(
        base / "data" / "raw", base / "data" / "processed"
    )
    print(f"Dataset maestro generado: {df_out.shape[0]:,} filas x {df_out.shape[1]} columnas")
    print(f"Tasa de insatisfacción (score <= 3): {audit_summary['tasa_insatisfaccion_pct']}%")
    print(
        f"Insatisfacción entrega a tiempo: {audit_summary['insatisfaccion_a_tiempo_pct']}% | "
        f"entrega tardía: {audit_summary['insatisfaccion_tardia_pct']}%"
    )
