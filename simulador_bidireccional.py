"""
Simulador de Flujo Automático y Bucle Bidireccional (SimPy + MQTT opcional).

Implementa el nivel Sobresaliente (Gemelo Digital Bidireccional: Físico <-> Digital):
  - Activo físico (Nivel 0-2 ISA-95): perforadora avanzando paso a paso en un sondaje
    mediante eventos discretos en SimPy, sujeta a deriva/ruido de sensores y pérdida de señal.
  - Flujo de ida (Físico -> Digital): publica telemetría en vivo (tópico MQTT opcional
    `mina/nivel2/sondaje/telemetria` y bus en memoria) hacia el motor N1..N5.
  - Flujo de vuelta (Digital -> Físico): cuando N5 detecta falla de sensor (`CMD_RECALIBRAR_SENSOR`)
    o incertidumbre alta (`CMD_REDUCIR_AVANCE_REMUESTREO`), devuelve automáticamente una consigna
    de control al simulador físico (tópico MQTT opcional `mina/nivel3/sondaje/consignas`),
    corrigiendo la deriva/ruido y estabilizando las lecturas siguientes.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import simpy

from etl_sombra_digital import ensure_audit_tables
from motor_nodos import DB_PATH, FEATURES, DigitalShadowEngine, run_node_pipeline

try:
    import paho.mqtt.client as mqtt

    MQTT_AVAILABLE = True
except Exception:
    MQTT_AVAILABLE = False


class OptionalMQTTBus:
    """Publica telemetría y consignas a un broker MQTT si existe; si no, opera en modo local."""

    def __init__(self, host: str = "localhost", port: int = 1883, enabled: bool = False):
        self.connected = False
        self.client = None
        if enabled and MQTT_AVAILABLE:
            try:
                client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
                client.connect(host, port, keepalive=15)
                client.loop_start()
                self.client = client
                self.connected = True
            except Exception:
                self.connected = False

    def publish(self, topic: str, payload: dict) -> None:
        if self.connected and self.client is not None:
            try:
                self.client.publish(topic, json.dumps(payload, default=str), qos=0)
            except Exception:
                pass

    def close(self) -> None:
        if self.connected and self.client is not None:
            try:
                self.client.loop_stop()
                self.client.disconnect()
            except Exception:
                pass


def run_bidirectional_simulation(
    engine: DigitalShadowEngine,
    hole_clean_df: pd.DataFrame,
    noise_level: float = 0.55,
    missing_rate: float = 0.18,
    icd_threshold: float = 0.80,
    enable_bidirectional: bool = True,
    use_mqtt: bool = False,
    mqtt_host: str = "localhost",
    mqtt_port: int = 1883,
    seed: int = 42,
    persist_to_db: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Ejecuta una simulación de eventos discretos (SimPy) paso a paso sobre un sondaje.
    Si `enable_bidirectional=True`, los comandos de N5 actúan de vuelta sobre los sensores
    y la velocidad de avance del simulador físico.
    """
    hole_sorted = hole_clean_df.sort_values("step_orden").reset_index(drop=True)
    col_stds = {col: max(1e-6, float(hole_sorted[col].std())) for col in ["clays", "chalcopyrite", "bornite", "bwi"]}
    rng = np.random.default_rng(seed)

    bus = OptionalMQTTBus(host=mqtt_host, port=mqtt_port, enabled=use_mqtt)
    env = simpy.Environment()

    # Estado físico dinámico de la perforadora (modificado por el lazo de retorno)
    state = {
        "effective_noise": noise_level,
        "effective_missing": missing_rate,
        "recalibrations": 0,
        "remuestreos": 0,
        "rop_factor": 1.0,  # 1.0 = avance normal, 0.5 = avance lento controlado
        "steps_since_recal": 99,
    }
    timeline = []

    def drilling_process():
        for idx in range(len(hole_sorted)):
            row = hole_sorted.iloc[idx].copy()

            # Deriva gradual natural si no hay recalibración reciente
            if state["steps_since_recal"] > 6:
                state["effective_noise"] = min(noise_level, state["effective_noise"] + 0.04 * noise_level)
                state["effective_missing"] = min(missing_rate, state["effective_missing"] + 0.03 * missing_rate)

            # Inyección física de ruido/desconexión según el estado actual del sensor
            if state["effective_noise"] > 0:
                for col in ["clays", "chalcopyrite", "bornite", "bwi"]:
                    val = float(row[col]) + float(rng.normal(0, state["effective_noise"] * col_stds[col]))
                    row[col] = max(0.0, val)
            if state["effective_missing"] > 0:
                for col in ["clays", "chalcopyrite", "rec"]:
                    if rng.random() < state["effective_missing"]:
                        row[col] = np.nan

            # Flujo Físico -> Digital (Nivel 2 -> Nivel 3)
            bus.publish(
                "mina/nivel2/sondaje/telemetria",
                {
                    "sim_t": env.now,
                    "hole_id": str(row["hole_id"]),
                    "step_orden": int(row["step_orden"]),
                    "z": float(row["z"]),
                },
            )

            trace = run_node_pipeline(engine, row, icd_threshold=icd_threshold)
            cmd = trace["comando_retorno"]
            efecto_fisico = "Sin intervención (flujo abierto / sombra)"

            # Flujo Digital -> Físico (Bucle Bidireccional Nivel 3 -> Nivel 2)
            if enable_bidirectional:
                if cmd == "CMD_RECALIBRAR_SENSOR":
                    state["effective_noise"] = round(noise_level * 0.25, 3)
                    state["effective_missing"] = round(missing_rate * 0.20, 3)
                    state["recalibrations"] += 1
                    state["steps_since_recal"] = 0
                    state["rop_factor"] = 0.6
                    efecto_fisico = "Sensor recalibrado (-75% ruido, -80% pérdida); ROP ajustada a 60%"
                elif cmd == "CMD_REDUCIR_AVANCE_REMUESTREO":
                    state["effective_noise"] = round(max(noise_level * 0.45, state["effective_noise"] * 0.70), 3)
                    state["remuestreos"] += 1
                    state["rop_factor"] = 0.5
                    efecto_fisico = "Avance reducido a 50% para re-muestreo de verificación"
                elif cmd == "CMD_ACTUALIZAR_BLOQUE_MINERAL":
                    state["rop_factor"] = 1.0
                    efecto_fisico = "Bloque mineral actualizado en MES; avance nominal 100%"
                else:
                    state["rop_factor"] = 1.0
                    efecto_fisico = "Operación nominal; monitoreo continuo"

                bus.publish(
                    "mina/nivel3/sondaje/consignas",
                    {
                        "sim_t": env.now,
                        "hole_id": str(row["hole_id"]),
                        "step_orden": int(row["step_orden"]),
                        "comando": cmd,
                        "efecto_fisico": efecto_fisico,
                    },
                )

            state["steps_since_recal"] += 1

            timeline.append(
                {
                    "sim_time_s": round(env.now, 1),
                    "hole_id": str(row["hole_id"]),
                    "step_orden": int(row["step_orden"]),
                    "z": float(row["z"]),
                    "cu_real": float(trace["cu_real"]),
                    "cu_pred": float(trace["cu_pred"]),
                    "error_cu_abs": round(abs(trace["cu_real"] - trace["cu_pred"]), 4),
                    "clase_real": trace["clase_real"],
                    "clase_pred": trace["clase_pred"],
                    "acierto": int(trace["clase_real"] == trace["clase_pred"]),
                    "icd": float(trace["icd"]),
                    "confianza_pct": float(trace["confianza_pct"]),
                    "estado_validacion": trace["estado_validacion"],
                    "decision_n5": trace["decision"],
                    "comando_retorno": cmd if enable_bidirectional else "NONE (Lazo Abierto)",
                    "efecto_fisico": efecto_fisico,
                    "ruido_efectivo": round(state["effective_noise"], 3),
                    "rop_pct": int(state["rop_factor"] * 100),
                    "latencia_ms": float(trace["latencia_ms"]),
                }
            )

            # Avance del reloj discreto SimPy (2.0 s por tramo normal; 3.5 s si reduce avance)
            yield env.timeout(2.0 if state["rop_factor"] >= 0.9 else 3.5)

    env.process(drilling_process())
    env.run()
    bus.close()

    df_sim = pd.DataFrame(timeline)

    if persist_to_db and enable_bidirectional and not df_sim.empty:
        with sqlite3.connect(DB_PATH) as conn:
            ensure_audit_tables(conn)
            conn.execute("DELETE FROM bitacora_control_bidireccional WHERE hole_id = ?", (str(df_sim["hole_id"].iloc[0]),))
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.executemany(
                """
                INSERT INTO bitacora_control_bidireccional (
                    timestamp, hole_id, step_orden, icd, clase_pred, cu_pred,
                    decision_n5, comando_retorno, efecto_fisico, latencia_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        ts,
                        r["hole_id"],
                        int(r["step_orden"]),
                        float(r["icd"]),
                        r["clase_pred"],
                        float(r["cu_pred"]),
                        r["decision_n5"],
                        r["comando_retorno"],
                        r["efecto_fisico"],
                        float(r["latencia_ms"]),
                    )
                    for _, r in df_sim.iterrows()
                ],
            )
            conn.commit()

    summary = {
        "modo": "Gemelo Bidireccional (Físico <-> Digital)" if enable_bidirectional else "Lazo Abierto (Sin Retorno)",
        "mqtt_conectado": bus.connected,
        "pasos_simulados": len(df_sim),
        "icd_promedio": round(float(df_sim["icd"].mean()), 3),
        "precision_pct": round(float(df_sim["acierto"].mean() * 100.0), 1),
        "mae_cu": round(float(df_sim["error_cu_abs"].mean()), 4),
        "recalibraciones_enviadas": state["recalibrations"],
        "remuestreos_enviados": state["remuestreos"],
        "latencia_media_ms": round(float(df_sim["latencia_ms"].mean()), 2),
    }
    return df_sim, summary
