# Gemelo / Sombra Digital Explicable Basada en 6 Nodos de Pensamiento (ISA-95)

**Asignatura:** TIC en Procesos Mineros (Semestre 202620) — Universidad Católica del Norte (UCN)  
**Docente Guía:** Alejandro Peña Salazar · **Equipo de Investigación N° 4**  
**Entregable:** Etapa 2 — Solución Funcional del Gemelo Digital (60%)

---

## 1. Propósito y Arquitectura por Capas (ISA-95)
Esta solución aborda la brecha detectada en la revisión sistemática PRISMA 2020 (`N = 474` artículos): la concentración del `86,1%` de la IA explicable minera en el Nivel 3 de oficina y la ausencia de trazabilidad inversa en tiempo real en el Nivel 2.

La arquitectura descompone la "caja negra" en **6 Nodos de Pensamiento** con **bucle bidireccional (`Físico ↔ Digital`)**:
* **Nivel 0–2 (Sensores / Simulación SimPy + MQTT):** `N1 · Percepción y Calidad del Dato (ICD)` — ingesta secuencial de sondajes, detección de datos faltantes y *outliers* (`> 1,5 × P95`).
* **Nivel 3 (Operaciones / Motor Analítico):**
  * `N2 · Inferencia Base`: Clasificador operacional (`Mineral`, `Transición`, `Estéril`) y regresor de ley `% Cu` con `XGBoost` entrenado sin fuga espacial (`151.976` bloques excluyendo los `25` sondajes evaluados).
  * `N3 · Atribución Causal Local`: Valores **TreeSHAP** nativos (`pred_contribs=True`) en milisegundos.
  * `N4 · Validación Físico-Geológica e Incertidumbre`: Balance estequiométrico de `% Cu` desde sulfuros (`calcosina`, `bornita`, `calcopirita`, `tennantita`), umbral de arcillas (`P95`) y entropía de Shannon.
* **Nivel 3–4 (Decisión y Auditoría):**
  * `N5 · Síntesis y Consigna Bidireccional`: Emite la decisión operacional y devuelve comandos de control al simulador (`CMD_RECALIBRAR_SENSOR`, `CMD_REDUCIR_AVANCE_REMUESTREO`, `CMD_ACTUALIZAR_BLOQUE_MINERAL`).
  * `N6 · Revisión Inversa (Backtracking)`: Permite al geólogo retroceder de `N5 → N1`, corregir sensores defectuosos, re-simular y persistir la auditoría en SQLite (`bitacora_auditoria_n6`).

---

## 2. Fuentes de Datos Declaradas (`Datasets_Hito2/`)
* `porphyry_block_model.csv`: Modelo de bloques de pórfido de cobre (`153.076` bloques limpios con coordenadas `x, y, z`, mineralogía de sulfuros/arcillas, ley `% Cu`, recuperación metalúrgica `rec` y dureza `bwi`). Los `25` perfiles verticales de mayor profundidad (`1.100` lecturas) simulan sondajes secuenciales y se excluyen del entrenamiento.
* `porphyry_mineralogy.csv`: Muestras base de referencia mineralógica (`741` muestras) para calibrar percentiles `P95`.
* `well_logs_facies_kansas.csv`: Dataset de diagrafías (`4.149` filas) procesado en el ETL para validar el manejo de sensores faltantes (`PE`).

---

## 3. Estructura del Repositorio
```text
Solucion_Sombra_Digital/
├── etl_sombra_digital.py        # Pipeline ETL -> SQLite + tablas de auditoría N6/Bidireccional
├── motor_nodos.py               # Motor de los 6 Nodos (XGBoost, TreeSHAP, N4, N6, Sensibilidad)
├── simulador_bidireccional.py   # Simulador de eventos discretos SimPy + bus MQTT opcional
├── app_sombra_digital.py        # Dashboard interactivo Streamlit (5 pestañas)
├── requirements.txt             # Dependencias Python
├── README.md                    # Instrucciones de ejecución y arquitectura
└── Datasets_Hito2/              # Datasets fuente y base SQLite generada
```

---

## 4. Instrucciones de Instalación y Ejecución
1. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Ejecutar el pipeline ETL (regenera `Datasets_Hito2/sombra_digital.db`):**
   ```bash
   python etl_sombra_digital.py
   ```
3. **Lanzar el panel interactivo del Gemelo Digital:**
   ```bash
   python -m streamlit run app_sombra_digital.py
   ```
   *(Opcional: si deseas ver la publicación real por MQTT además del bus local, inicia un broker Mosquitto en `localhost:1883` y activa la casilla **Publicar telemetría y consignas vía MQTT** en la barra lateral).*
