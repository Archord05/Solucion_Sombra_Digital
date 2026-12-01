"""
Motor de los 6 Nodos de Pensamiento para el Gemelo / Sombra Digital Explicable (Etapa 2 - UCN).

Características principales:
  - Entrenamiento XGBoost (GPU CUDA con fallback automático a CPU) sin fuga espacial.
  - Atribución causal local SHAP nativo (`pred_contribs=True`) en milisegundos.
  - Validación físico-geológica (estequiometría de sulfuros de Cu + arcillas P95 + entropía).
  - Persistencia en SQLite de Auditorías Inversas (Nodo 6) con recálculo de KPI 4 (PPA).
  - Módulo de Análisis de Sensibilidad y Límites del Modelo (Ruido × Datos Faltantes).

Nodos ISA-95:
  Niveles 0-1   : Activo Físico Simulado y Actuadores Virtuales (SimPy)
  N1 (Nivel 2)  : Percepción y Calidad del Dato en Borde (ICD dinámico)
  N2 (Nivel 3)  : Inferencia Base (Clasificación operacional + Ley Cu)
  N3 (Nivel 3)  : Atribución Causal Local (TreeSHAP)
  N4 (Nivel 3)  : Validación Físico-Geológica e Incertidumbre
  N5 (Nivel 3-4): Síntesis, Decisión Operacional y Consigna de Retorno
  N6 (Nivel 3-4): Revisión Inversa (Backtracking), Persistencia SQLite y Re-simulación
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, root_mean_squared_error
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

from etl_sombra_digital import ensure_audit_tables

DB_PATH = Path(__file__).resolve().parent / "Datasets_Hito2" / "sombra_digital.db"

FEATURES = [
    "clays",
    "chalcocite",
    "bornite",
    "chalcopyrite",
    "tennantite",
    "molibdenite",
    "pyrite",
    "rec",
    "bwi",
]

CU_FACTORS = {
    "chalcocite": 0.798,
    "bornite": 0.633,
    "chalcopyrite": 0.346,
    "tennantite": 0.475,
}


def detect_compute_device() -> str:
    """Detecta si XGBoost puede ejecutar entrenamiento en NVIDIA CUDA."""
    try:
        X_tmp = np.zeros((8, 2), dtype=np.float32)
        y_tmp = np.zeros(8, dtype=np.float32)
        probe = xgb.XGBRegressor(n_estimators=2, tree_method="hist", device="cuda")
        probe.fit(X_tmp, y_tmp)
        return "cuda"
    except Exception:
        return "cpu"


@dataclass
class DigitalShadowEngine:
    clf: xgb.XGBClassifier
    reg: xgb.XGBRegressor
    label_encoder: LabelEncoder
    medians: pd.Series
    p95_bounds: pd.Series
    classes: list[str]
    device: str
    train_time_s: float
    n_train_blocks: int


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga bloques de entrenamiento (excluyendo coordenadas de sondajes) y 25 sondajes."""
    with sqlite3.connect(DB_PATH) as conn:
        ensure_audit_tables(conn)
        sondajes = pd.read_sql("SELECT * FROM sondajes_simulados", conn)
        bloques = pd.read_sql("SELECT * FROM bloques_limpios", conn)
    sondaje_coords = set(zip(sondajes["x"], sondajes["y"]))
    mask_train = [
        (x, y) not in sondaje_coords for x, y in zip(bloques["x"], bloques["y"])
    ]
    bloques_train = bloques.loc[mask_train].copy()
    return bloques_train, sondajes


def train_engine(bloques_train: pd.DataFrame) -> DigitalShadowEngine:
    """Entrena XGBoost Clasificador y Regresor sin fuga espacial."""
    t0 = time.perf_counter()
    device = detect_compute_device()

    X = bloques_train[FEATURES].copy()
    medians = X.median()
    X = X.fillna(medians).astype(np.float32)
    p95_bounds = X.quantile(0.95)

    le = LabelEncoder()
    y_cls = le.fit_transform(bloques_train["clase_operacional"])
    y_reg = bloques_train["cu"].astype(np.float32).values

    clf = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=8,
        learning_rate=0.08,
        tree_method="hist",
        device=device,
        random_state=42,
    )
    clf.fit(X, y_cls)

    reg = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=8,
        learning_rate=0.08,
        tree_method="hist",
        device=device,
        random_state=42,
    )
    reg.fit(X, y_reg)

    if device == "cuda":
        clf.get_booster().set_param({"device": "cpu"})
        reg.get_booster().set_param({"device": "cpu"})

    train_time_s = round(time.perf_counter() - t0, 3)
    return DigitalShadowEngine(
        clf=clf,
        reg=reg,
        label_encoder=le,
        medians=medians,
        p95_bounds=p95_bounds,
        classes=list(le.classes_),
        device=device,
        train_time_s=train_time_s,
        n_train_blocks=len(bloques_train),
    )


def apply_field_perturbation(
    df: pd.DataFrame, noise_level: float = 0.0, missing_rate: float = 0.0, seed: int = 42
) -> pd.DataFrame:
    """Inyecta perturbaciones realistas de terreno (ruido gaussiano y desconexión de sensores)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    if noise_level > 0:
        for col in ["clays", "chalcopyrite", "bornite", "bwi"]:
            std = out[col].std()
            if pd.notna(std) and std > 0:
                out[col] = (out[col] + rng.normal(0, noise_level * std, size=len(out))).clip(lower=0)
    if missing_rate > 0:
        for col in ["clays", "chalcopyrite", "rec"]:
            mask = rng.random(len(out)) < missing_rate
            out.loc[mask, col] = np.nan
    return out


def _evaluate_n4_n5(
    clean_vals: pd.Series,
    probs: np.ndarray,
    clase_pred: str,
    cu_pred: float,
    icd: float,
    n_missing: int,
    p95_bounds: pd.Series,
    icd_threshold: float = 0.80,
) -> tuple[float, float, list[str], str, str, str]:
    """Lógica de Nodo 4 (Dominio + Incertidumbre) y Nodo 5 (Decisión + Consigna Bidireccional)."""
    eps = 1e-9
    entropy = float(-np.sum(probs * np.log(probs + eps)) / np.log(len(probs)))
    confianza_pct = round((1.0 - entropy) * 100.0, 1)

    cu_teorico = sum(float(clean_vals[m]) * f for m, f in CU_FACTORS.items())
    desajuste_estequio = abs(cu_pred - cu_teorico)

    banderas = []
    if icd < icd_threshold:
        banderas.append(f"Baja calidad dato (ICD={icd:.2f})")
    if confianza_pct < 65.0:
        banderas.append(f"Alta entropía ({confianza_pct}%)")
    if desajuste_estequio > 0.25:
        banderas.append(f"Desajuste estequio Cu ({desajuste_estequio:.2f}%)")
    if float(clean_vals["clays"]) > float(p95_bounds["clays"]):
        banderas.append("Arcillas > P95")

    estado_validacion = "Alerta: Incertidumbre / Dominio" if banderas else "Valido"

    if n_missing >= 2 or icd < 0.65:
        decision = "Retener y Recalibrar Sensor"
        comando = "CMD_RECALIBRAR_SENSOR"
    elif banderas:
        decision = "Retener y Solicitar Re-muestreo"
        comando = "CMD_REDUCIR_AVANCE_REMUESTREO"
    elif clase_pred == "Mineral":
        decision = "Aceptar Bloque como Mineral"
        comando = "CMD_ACTUALIZAR_BLOQUE_MINERAL"
    elif clase_pred == "Transicion":
        decision = "Clasificar Transicion (Monitorear)"
        comando = "CMD_MONITOREAR_CONTACTO"
    else:
        decision = "Aceptar Bloque como Esteril"
        comando = "CMD_MANTENER_AVANCE_ESTERIL"

    return confianza_pct, round(cu_teorico, 4), banderas, estado_validacion, decision, comando


def run_node_pipeline(
    engine: DigitalShadowEngine, row: pd.Series, icd_threshold: float = 0.80
) -> dict:
    """Ejecuta los Nodos N1 -> N5 para una lectura individual (usado en Streaming y N6)."""
    t0 = time.perf_counter()

    raw_vals = row[FEATURES]
    n_missing = int(raw_vals.isna().sum())
    missing_cols = [c for c in FEATURES if pd.isna(raw_vals[c])]
    clean_vals = raw_vals.fillna(engine.medians)

    outliers = [c for c in FEATURES if clean_vals[c] > engine.p95_bounds[c] * 1.5]
    icd = round(max(0.0, 1.0 - 0.15 * n_missing - 0.08 * len(outliers)), 3)

    X_arr = clean_vals.values.astype(np.float32).reshape(1, -1)
    dmat = xgb.DMatrix(X_arr, feature_names=FEATURES)

    probs = engine.clf.get_booster().predict(dmat)[0]
    pred_idx = int(np.argmax(probs))
    clase_pred = engine.classes[pred_idx]
    prob_max = float(probs[pred_idx])
    cu_pred = float(engine.reg.get_booster().predict(dmat)[0])

    shap_full = engine.reg.get_booster().predict(dmat, pred_contribs=True)[0]
    shap_vals = shap_full[:-1]
    shap_dict = {feat: round(float(val), 4) for feat, val in zip(FEATURES, shap_vals)}
    top_drivers = sorted(shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]

    confianza_pct, cu_teorico, banderas, estado_validacion, decision, comando = _evaluate_n4_n5(
        clean_vals, probs, clase_pred, cu_pred, icd, n_missing, engine.p95_bounds, icd_threshold
    )
    latencia_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "hole_id": row.get("hole_id", "N/A"),
        "step_orden": int(row.get("step_orden", 0)),
        "z": float(row.get("z", 0.0)),
        "cu_real": float(row.get("cu", 0.0)),
        "clase_real": row.get("clase_operacional", "N/A"),
        "icd": icd,
        "missing_cols": missing_cols,
        "outliers": outliers,
        "clase_pred": clase_pred,
        "prob_max": round(prob_max, 3),
        "cu_pred": round(cu_pred, 4),
        "shap_dict": shap_dict,
        "top_drivers": top_drivers,
        "confianza_pct": confianza_pct,
        "cu_teorico": cu_teorico,
        "banderas": banderas,
        "estado_validacion": estado_validacion,
        "decision": decision,
        "comando_retorno": comando,
        "latencia_ms": latencia_ms,
    }


def evaluate_scenarios(
    engine: DigitalShadowEngine,
    sondajes_df: pd.DataFrame,
    noise_level: float = 0.45,
    missing_rate: float = 0.15,
    icd_threshold: float = 0.80,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Evalúa Escenario A (Caja Negra) vs. Escenario B (Sombra/Gemelo 6 Nodos).
    Devuelve (df_res, perturbed_df, kpis) para garantizar consistencia total entre vistas.
    """
    perturbed = apply_field_perturbation(
        sondajes_df, noise_level=noise_level, missing_rate=missing_rate, seed=seed
    ).reset_index(drop=True)

    t_total0 = time.perf_counter()

    # N1 vectorizado
    X_raw = perturbed[FEATURES]
    missing_mask = X_raw.isna()
    n_missing_arr = missing_mask.sum(axis=1).to_numpy()
    X_clean = X_raw.fillna(engine.medians).astype(np.float32)

    # N2 + N3 vectorizado
    X_arr = X_clean.to_numpy()
    dmat = xgb.DMatrix(X_arr, feature_names=FEATURES)
    probs_all = engine.clf.get_booster().predict(dmat)
    cu_pred_all = engine.reg.get_booster().predict(dmat)
    shap_all = engine.reg.get_booster().predict(dmat, pred_contribs=True)[:, :-1]

    records = []
    for i in range(len(perturbed)):
        row = perturbed.iloc[i]
        clean_vals = X_clean.iloc[i]
        n_miss = int(n_missing_arr[i])
        outliers = [c for c in FEATURES if clean_vals[c] > engine.p95_bounds[c] * 1.5]
        icd = round(max(0.0, 1.0 - 0.15 * n_miss - 0.08 * len(outliers)), 3)

        probs = probs_all[i]
        pred_idx = int(np.argmax(probs))
        clase_pred = engine.classes[pred_idx]
        cu_pred = float(cu_pred_all[i])

        shap_dict = {f: round(float(v), 4) for f, v in zip(FEATURES, shap_all[i])}
        top_drivers = sorted(shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]

        confianza_pct, cu_teorico, banderas, estado_validacion, decision, comando = _evaluate_n4_n5(
            clean_vals, probs, clase_pred, cu_pred, icd, n_miss, engine.p95_bounds, icd_threshold
        )

        records.append(
            {
                "hole_id": row["hole_id"],
                "step_orden": int(row["step_orden"]),
                "z": float(row["z"]),
                "cu_real": float(row["cu"]),
                "clase_real": row["clase_operacional"],
                "icd": icd,
                "clase_pred": clase_pred,
                "prob_max": round(float(probs[pred_idx]), 3),
                "cu_pred": round(cu_pred, 4),
                "shap_dict": shap_dict,
                "top_drivers": top_drivers,
                "confianza_pct": confianza_pct,
                "cu_teorico": cu_teorico,
                "banderas": banderas,
                "estado_validacion": estado_validacion,
                "decision": decision,
                "comando_retorno": comando,
            }
        )

    # Latencia extremo a extremo real (N1 -> N5) por lectura
    t_total_ms = (time.perf_counter() - t_total0) * 1000.0
    latencia_e2e_ms = round(t_total_ms / max(1, len(perturbed)), 3)

    df_res = pd.DataFrame(records)
    df_res["latencia_ms"] = latencia_e2e_ms

    # Incorporar correcciones persistidas de N6 si existen en SQLite
    audits_df = load_n6_audits()
    df_res["clase_post_n6"] = df_res["clase_pred"]
    if not audits_df.empty:
        latest_audits = audits_df.drop_duplicates(subset=["hole_id", "step_orden"], keep="last")
        audit_map = {
            (r["hole_id"], int(r["step_orden"])): r["clase_auditada"]
            for _, r in latest_audits.iterrows()
        }
        df_res["clase_post_n6"] = [
            audit_map.get((h, int(s)), cp)
            for h, s, cp in zip(df_res["hole_id"], df_res["step_orden"], df_res["clase_pred"])
        ]

    f1_a = f1_score(df_res["clase_real"], df_res["clase_pred"], average="macro")
    acc_a = accuracy_score(df_res["clase_real"], df_res["clase_pred"])
    rmse_a = root_mean_squared_error(df_res["cu_real"], df_res["cu_pred"])

    valid_mask = df_res["estado_validacion"] == "Valido"
    if valid_mask.sum() > 0:
        f1_b = f1_score(
            df_res.loc[valid_mask, "clase_real"],
            df_res.loc[valid_mask, "clase_pred"],
            average="macro",
        )
        acc_b = accuracy_score(
            df_res.loc[valid_mask, "clase_real"],
            df_res.loc[valid_mask, "clase_pred"],
        )
        rmse_b = root_mean_squared_error(
            df_res.loc[valid_mask, "cu_real"], df_res.loc[valid_mask, "cu_pred"]
        )
    else:
        f1_b, acc_b, rmse_b = f1_a, acc_a, rmse_a

    # KPI 4: Precisión Post-Auditoría (sobre bloques aceptados + auditados en N6)
    ppa_pct = round(100.0 * accuracy_score(df_res["clase_real"], df_res["clase_post_n6"]), 1)

    errores_totales = df_res["clase_real"] != df_res["clase_pred"]
    errores_interceptados = (errores_totales & (~valid_mask)).sum()
    tasa_incertidumbre_controlada = round(
        100.0 * errores_interceptados / max(1, errores_totales.sum()), 1
    )
    tasa_retencion_pct = round(100.0 * (~valid_mask).mean(), 1)

    kpis = {
        "device": engine.device.upper(),
        "train_time_s": engine.train_time_s,
        "n_train_blocks": engine.n_train_blocks,
        "trazabilidad_pct": 100.0,
        "incertidumbre_controlada_pct": float(tasa_incertidumbre_controlada),
        "latencia_media_ms": latencia_e2e_ms,
        "f1_caja_negra": round(float(f1_a), 3),
        "f1_sombra_validada": round(float(f1_b), 3),
        "acc_caja_negra_pct": round(float(acc_a) * 100.0, 1),
        "acc_sombra_validada_pct": round(float(acc_b) * 100.0, 1),
        "ppa_post_n6_pct": float(ppa_pct),
        "rmse_caja_negra": round(float(rmse_a), 4),
        "rmse_sombra_validada": round(float(rmse_b), 4),
        "total_lecturas": len(df_res),
        "alertas_emitidas": int((~valid_mask).sum()),
        "tasa_retencion_pct": float(tasa_retencion_pct),
        "errores_totales_a": int(errores_totales.sum()),
        "errores_interceptados_b": int(errores_interceptados),
        "auditorias_n6_guardadas": len(audits_df),
    }
    return df_res, perturbed, kpis


def run_sensitivity_grid(
    engine: DigitalShadowEngine,
    sondajes_df: pd.DataFrame,
    noise_grid: list[float] | None = None,
    missing_grid: list[float] | None = None,
    icd_threshold: float = 0.80,
) -> pd.DataFrame:
    """
    Ejecuta un análisis sistemático de sensibilidad (Ruido × Datos Faltantes)
    para delimitar las zonas seguras y los límites operacionales del modelo.
    """
    if noise_grid is None:
        noise_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    if missing_grid is None:
        missing_grid = [0.0, 0.10, 0.20, 0.30, 0.40]

    rows = []
    for nl in noise_grid:
        for mr in missing_grid:
            _, _, k = evaluate_scenarios(
                engine, sondajes_df, noise_level=nl, missing_rate=mr, icd_threshold=icd_threshold
            )
            rows.append(
                {
                    "ruido_sigma": nl,
                    "datos_perdidos_pct": int(round(mr * 100)),
                    "f1_caja_negra_pct": round(k["f1_caja_negra"] * 100, 1),
                    "f1_sombra_pct": round(k["f1_sombra_validada"] * 100, 1),
                    "ganancia_f1_pts": round((k["f1_sombra_validada"] - k["f1_caja_negra"]) * 100, 1),
                    "rmse_caja_negra": k["rmse_caja_negra"],
                    "rmse_sombra": k["rmse_sombra_validada"],
                    "errores_interceptados_pct": k["incertidumbre_controlada_pct"],
                    "tasa_retencion_pct": k["tasa_retencion_pct"],
                }
            )
    return pd.DataFrame(rows)


def save_n6_audit(
    trace_orig: dict, trace_new: dict, motivo: str = "Corrección de sensor por auditoría N6"
) -> None:
    """Persiste una auditoría inversa del Nodo 6 en SQLite."""
    with sqlite3.connect(DB_PATH) as conn:
        ensure_audit_tables(conn)
        conn.execute(
            """
            INSERT INTO bitacora_auditoria_n6 (
                timestamp, hole_id, step_orden, clase_real,
                clase_original, clase_auditada, cu_original, cu_auditado,
                icd_original, icd_auditado, decision_original, decision_auditada,
                motivo_auditoria
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                str(trace_orig["hole_id"]),
                int(trace_orig["step_orden"]),
                str(trace_orig["clase_real"]),
                str(trace_orig["clase_pred"]),
                str(trace_new["clase_pred"]),
                float(trace_orig["cu_pred"]),
                float(trace_new["cu_pred"]),
                float(trace_orig["icd"]),
                float(trace_new["icd"]),
                str(trace_orig["decision"]),
                str(trace_new["decision"]),
                motivo,
            ),
        )
        conn.commit()


def load_n6_audits() -> pd.DataFrame:
    """Carga el historial persistido de auditorías inversas del Nodo 6."""
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        ensure_audit_tables(conn)
        return pd.read_sql("SELECT * FROM bitacora_auditoria_n6 ORDER BY id DESC", conn)


def clear_n6_audits() -> None:
    """Limpia la bitácora del Nodo 6 para reiniciar demos."""
    with sqlite3.connect(DB_PATH) as conn:
        ensure_audit_tables(conn)
        conn.execute("DELETE FROM bitacora_auditoria_n6")
        conn.commit()
