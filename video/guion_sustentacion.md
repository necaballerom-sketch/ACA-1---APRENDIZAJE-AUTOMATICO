# Guion de Sustentación — Proyecto Integrador ACA 1 (CUN)

**Duración total:** 4 min 27 s  
**Voces:** Nicols Ernesto Caballero Modera (`es-CO-GonzaloNeural`) & Paola Andrea Castillo Ruiz (`es-CO-SalomeNeural`)

### [00:00] Nicols Ernesto Caballero Modera — `portada` (24.6s)
Un saludo al docente Hamilton Rivera Flor y a los compañeros de la Especialización en Inteligencia Artificial de la CUN. Soy Nicols Caballero y junto con Paola Castillo presentamos nuestro ACA 1 de Aprendizaje Automático. En el marketplace Olist, el veintiuno por ciento de los pedidos entregados reciben calificaciones bajas de una a tres estrellas, y cuando hay retraso logístico, esa insatisfacción salta del diecisiete coma dos al sesenta y cinco coma tres por ciento.

### [00:24] Paola Andrea Castillo Ruiz — `portada` (18.7s)
Hola a todos. El problema para CRM es enterarse solo después de publicada la reseña negativa. Nuestro objetivo fue integrar datos multi-tabla, comparar tres modelos de Machine Learning y desplegar una app en Streamlit para anticipar ese riesgo al completarse la entrega y activar acciones de retención.

### [00:44] Paola Andrea Castillo Ruiz — `arquitectura` (23.7s)
Integramos las nueve tablas oficiales de Olist con más de un millón quinientos cincuenta mil registros brutos: órdenes, ítems, pagos, productos, categorías, clientes, vendedores, reseñas y más de un millón de puntos de geolocalización. Depuramos cuarenta y dos coordenadas GPS fuera de Brasil para calcular distancias exactas mediante la fórmula de Haversine.

### [01:08] Nicols Ernesto Caballero Modera — `arquitectura` (18.4s)
Para evitar fuga de datos, excluimos textos y fechas de reseñas y consolidamos noventa y cinco mil ochocientos veinticuatro pedidos con partición estratificada setenta, quince y quince por ciento. Imputación, escalado, codificación y la reputación histórica suavizada de cada vendedor se calcularon fuera de pliegue únicamente en entrenamiento.

### [01:26] Nicols Ernesto Caballero Modera — `eda` (17.0s)
El análisis exploratorio revela un punto de quiebre claro. Mientras las entregas anticipadas o a tiempo mantienen tasas de insatisfacción entre dieciséis y veintidós por ciento, superar tres días de retraso eleva el riesgo al setenta y dos por ciento, y pasar de siete días lo lleva por encima del ochenta y siete por ciento.

### [01:44] Paola Andrea Castillo Ruiz — `modelos` (21.2s)
Sobre treinta y tres variables explicativas —cincuenta y nueve codificadas— entrenamos tres familias distintas: una Regresión Logística regularizada L2 balanceada como línea base interpretable, y un ensamble XGBoost con regularización L1 y L2, submuestreo del ochenta por ciento y parada temprana en la iteración ciento treinta y dos.

### [02:05] Nicols Ernesto Caballero Modera — `modelos` (19.2s)
Como tercer modelo implementamos la red neuronal Tabular Risk MLP en PyTorch: cuatro bloques con conexión residual, normalización por lotes, activación SiLU y Dropout del veinticinco por ciento. Con optimizador AdamW, pérdida ponderada y Early Stopping, alcanzó su mejor generalización en la sexta época sin sobreajuste.

### [02:25] Paola Andrea Castillo Ruiz — `evaluacion` (23.8s)
En los catorce mil trescientos setenta y cuatro pedidos sellados de prueba, XGBoost lideró con ROC-AUC de cero punto setenta y uno cuarenta, PR-AUC de cero punto cincuenta setenta y cuatro y F1 de cero punto cuarenta y cinco sesenta y dos. La red neuronal PyTorch empató prácticamente en PR-AUC con cero punto cincuenta treinta y dos y logró el mayor Recall con cincuenta y dos coma tres por ciento.

### [02:49] Nicols Ernesto Caballero Modera — `negocio` (21.4s)
La entrega tardía, el número de ítems, los días de retraso y el historial del vendedor dominan la importancia en XGBoost. Si CRM aplica un incentivo preventivo de quince reales solo al diez por ciento de pedidos de mayor riesgo, XGBoost logra sesenta y seis por ciento de precisión —tres coma catorce veces la tasa base— y un ahorro neto de doce mil setecientos treinta y tres reales por cada diez mil entregas.

### [03:11] Paola Andrea Castillo Ruiz — `live_demo_1` (30.0s)
Veamos ahora nuestra aplicación en Streamlit funcionando en vivo. En el simulador cargamos un pedido crítico con nueve días de retraso y tres ítems: los tres modelos se ejecutan en paralelo y coinciden en activar la alerta roja de riesgo alto —noventa y seis coma cuatro por ciento en XGBoost y noventa y seis coma ocho en la red neuronal— con la acción CRM recomendada. Al cambiar en vivo desde la barra lateral al escenario de entrega óptima a tiempo, los tres algoritmos recalculan al instante hacia riesgo bajo en verde.

### [03:42] Nicols Ernesto Caballero Modera — `live_demo_2` (18.5s)
En la pestaña Comparativa y ROI se consultan las curvas interactivas ROC y Precision-Recall en Plotly y se simula en tiempo real el retorno económico ajustando costos de campaña y valor del cliente. Finalmente, el explorador de casos reales permite auditar pedidos del conjunto de prueba contrastando el puntaje real del cliente frente a las tres predicciones.

### [04:01] Paola Andrea Castillo Ruiz — `cierre` (15.8s)
En síntesis, el cumplimiento logístico determina la retención en e-commerce: XGBoost entrega el mejor equilibrio entre precisión, velocidad y retorno financiero, mientras la red neuronal en PyTorch destaca cuando se prioriza máxima sensibilidad.

### [04:17] Nicols Ernesto Caballero Modera — `cierre` (9.1s)
El notebook reproducible, el repositorio y la app interactiva están enlazados mediante códigos QR en nuestro póster PDF. Muchas gracias por su atención.
