# Sombra Digital Explicable con Extensión Bidireccional Simulada (6 Nodos de Pensamiento · ISA-95)

**Asignatura:** TIC en Procesos Mineros (Semestre 202620) — Universidad Católica del Norte (UCN)  
**Docente Guía:** Alejandro Peña Salazar · **Equipo de Investigación N° 3**  
**Integrantes:** Sean Castillo, Juan Almonte, Christian Aguilar, Adolfo Alonso, Gabriel Cruz  
**Entregable:** Etapa 2 — Solución Funcional de Sombra Digital con Extensión Bidireccional Simulada (60%)

---

## 1. Propósito y Arquitectura por Capas (ISA-95)
Esta solución aborda la brecha detectada en la revisión sistemática PRISMA 2020 (`N = 474` artículos): la concentración del `86,1%` de la IA explicable minera en el Nivel 3 de oficina y la ausencia de trazabilidad inversa en tiempo real en el Nivel 2.

La arquitectura se fundamenta en un núcleo de **Sombra Digital Explicable (`Físico → Digital`)** sobre datos reales de pórfido de cobre, complementado con una **extensión de bucle bidireccional simulado (`Físico ↔ Digital` en SimPy/MQTT)** distribuida en **6 Nodos de Pensamiento**:
* **Niveles 0–1 (Activo Físico y Sensores / SimPy):** Perforadora simulada por eventos discretos en 25 sondajes verticales (`1.100` lecturas) y actuadores virtuales de recalibración y velocidad de avance (`ROP`).
* **Nivel 2 (SCADA / Streaming + Borde):** Bus de telemetría/consignas (`MQTT` opcional o local) y `N1 · Percepción y Calidad del Dato (ICD)` — detección en línea de canales desconectados (`NaN`) y *outliers* (`> 1,5 × P95`).
* **Nivel 3 (MES / Motor Analítico Explicable):**
  * `N2 · Inferencia Base`: Clasificador operacional (`Mineral`, `Transición`, `Estéril`) y regresor de ley `% Cu` con `XGBoost` entrenado sin fuga espacial (`151.976` bloques excluyendo los `25` sondajes evaluados).
  * `N3 · Atribución Causal Local`: Valores **TreeSHAP** nativos (`pred_contribs=True`) en milisegundos.
  * `N4 · Validación Físico-Geológica e Incertidumbre`: Balance estequiométrico de `% Cu` desde sulfuros (`calcosina`, `bornita`, `calcopirita`, `tennantita`), umbral de arcillas (`P95` calibrado sobre los bloques de entrenamiento) y entropía de Shannon.
* **Niveles 3–4 (Interfaz Operación–Planificación y Auditoría):**
  * `N5 · Síntesis y Consigna Bidireccional`: Emite la decisión operacional y devuelve comandos de control al simulador (`CMD_RECALIBRAR_SENSOR`, `CMD_REDUCIR_AVANCE_REMUESTREO`, `CMD_ACTUALIZAR_BLOQUE_MINERAL`).
  * `N6 · Revisión Inversa (Backtracking)`: Permite al geólogo retroceder de `N5 → N1`, corregir sensores defectuosos, re-simular y persistir la auditoría en SQLite (`bitacora_auditoria_n6`).

---

## 2. Fuentes de Datos Declaradas (`Datasets_Hito2/`)
* `porphyry_block_model.csv`: Modelo de bloques de pórfido de cobre (`153.076` bloques limpios con coordenadas `x, y, z`, mineralogía de sulfuros/arcillas, ley `% Cu`, recuperación metalúrgica `rec` y dureza `bwi`). Los `25` perfiles verticales de mayor profundidad (`1.100` lecturas) simulan sondajes secuenciales y se excluyen del entrenamiento (`151.976` bloques de calibración multivariable y percentiles `P95` operacionales).
* `porphyry_mineralogy.csv`: Muestras base de referencia mineralógica (`741` muestras) utilizadas en la etapa ETL para calibrar percentiles de referencia (`P05` y `P95` de arcillas = `9,47%`) y auditar alertas de dominio.
* `well_logs_facies_kansas.csv`: Dataset auxiliar de diagrafías (`4.149` filas) procesado en el ETL para verificar el índice estático de calidad del dato frente a canales faltantes reales (`PE` ausente en `917` registros).
* `porphyry_zircon_geochem.csv`: Compilación geoquímica regional de circones en sistemas porfídicos (`19.642` registros), conservada en el repositorio como antecedente exploratorio evaluado y descartado del motor `N1–N6` por carecer de coordenadas 3D de bloque `(x, y, z)` y leyes `% Cu` emparejadas.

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
3. **Lanzar el panel interactivo de la Sombra Digital:**
   ```bash
   python -m streamlit run app_sombra_digital.py
   ```
   *(Opcional: si deseas ver la publicación real por MQTT además del bus local, inicia un broker Mosquitto en `localhost:1883` y activa la casilla **Publicar telemetría y consignas vía MQTT** en la barra lateral).*
