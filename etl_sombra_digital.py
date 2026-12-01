"""
ETL para Gemelo / Sombra Digital Explicable (Etapa 2 - TIC en Procesos Mineros, UCN).

Extrae los datasets base en Datasets_Hito2/, aplica reglas de limpieza,
cálculo del Índice de Calidad del Dato (ICD), etiquetas operacionales y
coherencia físico-mineralógica, y carga las tablas resultantes en SQLite
(incluyendo tablas de bitácora para Auditoría Inversa N6 y Control Bidireccional)
y CSV para alimentar los 6 Nodos de Pensamiento (Nivel 0-2 <-> Nivel 3-4 ISA-95).
"""

from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent / "Datasets_Hito2"
DB_PATH = BASE_DIR / "sombra_digital.db"
STREAM_CSV_PATH = BASE_DIR / "sondajes_streaming_ready.csv"

MINERAL_COLS = [
    "clays",
    "chalcocite",
    "bornite",
    "chalcopyrite",
    "tennantite",
    "molibdenite",
    "pyrite",
]

# Factores estequiométricos aproximados de contenido de Cu por especie mineral (%)
CU_FACTORS = {
    "chalcocite": 0.798,
    "bornite": 0.633,
    "chalcopyrite": 0.346,
    "tennantite": 0.475,
}


def extract_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract: Carga los datasets crudos desde Datasets_Hito2/."""
    blocks = pd.read_csv(BASE_DIR / "porphyry_block_model.csv")
    mineralogy = pd.read_csv(BASE_DIR / "porphyry_mineralogy.csv")
    well_logs = pd.read_csv(BASE_DIR / "well_logs_facies_kansas.csv")
    return blocks, mineralogy, well_logs


def compute_data_quality_index(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """
    Calcula el Índice de Calidad del Dato estático de pre-ingesta ETL (0..1) por fila.
    Nota: En operación en tiempo real, el Nodo 1 (motor_nodos.py) calcula el ICD dinámico
    de borde según canales faltantes (NaN) y outliers (> 1,5 × P95).
    """
    non_null_ratio = df[cols].notna().mean(axis=1)
    non_neg_ratio = (df[cols].fillna(0) >= 0).mean(axis=1)
    return (0.7 * non_null_ratio + 0.3 * non_neg_ratio).round(4)


def transform_blocks(blocks: pd.DataFrame, ref_stats: pd.DataFrame) -> pd.DataFrame:
    """Transform: Limpia, valida coherencia mineralógica y etiqueta bloques."""
    df = blocks.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # Eliminar filas sin coordenadas o sin ley/recuperación objetivo
    df = df.dropna(subset=["x", "y", "z", "cu", "rec"]).copy()

    num_cols = MINERAL_COLS + ["cu", "mo", "as", "rec", "bwi"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["icd"] = compute_data_quality_index(df, num_cols)

    # Regla operacional de ley de corte (Pórfido Cu)
    df["clase_operacional"] = np.select(
        [df["cu"] >= 0.30, df["cu"] >= 0.15],
        ["Mineral", "Transicion"],
        default="Esteril",
    )

    # Coherencia físico-mineralógica (para Nodo 4): Cu teórico desde sulfuros
    cu_est = sum(df[m].fillna(0) * factor for m, factor in CU_FACTORS.items())
    df["cu_mineral_est"] = cu_est.round(4)
    df["diff_cu_estequio"] = (df["cu"] - df["cu_mineral_est"]).abs().round(4)

    # Alertas de dominio geológico/metalúrgico (arcillas > P95, arsénico > 0.05 o desajuste Cu)
    p95_clays = float(ref_stats.loc["clays", "p95"])
    df["alerta_dominio"] = np.where(
        (df["clays"] > p95_clays) | (df["as"] > 0.05) | (df["diff_cu_estequio"] > 0.25),
        1,
        0,
    )
    return df


def build_simulated_drillholes(blocks_clean: pd.DataFrame, max_holes: int = 25) -> pd.DataFrame:
    """Genera sondajes verticales (x, y) ordenados de superficie a profundidad (z desc)."""
    counts = blocks_clean.groupby(["x", "y"]).size().reset_index(name="n_blocks")
    top_xy = counts.sort_values("n_blocks", ascending=False).head(max_holes)[["x", "y"]]

    sondajes = blocks_clean.merge(top_xy, on=["x", "y"], how="inner").copy()
    sondajes = sondajes.sort_values(["x", "y", "z"], ascending=[True, True, False]).reset_index(drop=True)

    sondajes["hole_id"] = "DH_" + sondajes["x"].astype(str) + "_" + sondajes["y"].astype(str)
    sondajes["step_orden"] = sondajes.groupby("hole_id").cumcount() + 1
    return sondajes


def transform_well_logs(well_logs: pd.DataFrame) -> pd.DataFrame:
    """Transform: Prepara diagrafías conservando nulos en PE con bandera ICD."""
    df = well_logs.copy()
    feature_cols = ["GR", "ILD_log10", "DeltaPHI", "PHIND", "PE", "NM_M", "RELPOS"]
    df["icd"] = compute_data_quality_index(df, feature_cols)
    df["pe_faltante"] = df["PE"].isna().astype(int)
    return df


def ensure_audit_tables(conn: sqlite3.Connection) -> None:
    """Crea tablas persistentes para bitácoras de Nodo 6 y Control Bidireccional."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bitacora_auditoria_n6 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            hole_id TEXT NOT NULL,
            step_orden INTEGER NOT NULL,
            clase_real TEXT,
            clase_original TEXT,
            clase_auditada TEXT,
            cu_original REAL,
            cu_auditado REAL,
            icd_original REAL,
            icd_auditado REAL,
            decision_original TEXT,
            decision_auditada TEXT,
            motivo_auditoria TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bitacora_control_bidireccional (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            hole_id TEXT NOT NULL,
            step_orden INTEGER NOT NULL,
            icd REAL,
            clase_pred TEXT,
            cu_pred REAL,
            decision_n5 TEXT,
            comando_retorno TEXT,
            efecto_fisico TEXT,
            latencia_ms REAL
        )
        """
    )
    conn.commit()


def load_outputs(
    blocks_clean: pd.DataFrame,
    sondajes: pd.DataFrame,
    mineralogy: pd.DataFrame,
    well_logs_clean: pd.DataFrame,
) -> None:
    """Load: Guarda tablas limpias y tablas de auditoría en SQLite y CSV."""
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        blocks_clean.to_sql("bloques_limpios", conn, index=False)
        sondajes.to_sql("sondajes_simulados", conn, index=False)
        mineralogy.to_sql("muestras_mineralogia", conn, index=False)
        well_logs_clean.to_sql("diagrafias_limpias", conn, index=False)
        ensure_audit_tables(conn)

    sondajes.to_csv(STREAM_CSV_PATH, index=False)


def main() -> None:
    blocks_raw, mineralogy_raw, well_logs_raw = extract_sources()

    ref_stats = mineralogy_raw[MINERAL_COLS].quantile([0.05, 0.95]).T
    ref_stats.columns = ["p05", "p95"]

    blocks_clean = transform_blocks(blocks_raw, ref_stats)
    sondajes = build_simulated_drillholes(blocks_clean, max_holes=25)
    well_logs_clean = transform_well_logs(well_logs_raw)

    load_outputs(blocks_clean, sondajes, mineralogy_raw, well_logs_clean)

    print("=== ETL COMPLETADA CON ÉXITO ===")
    print(f"Base SQLite : {DB_PATH}")
    print(f"CSV Stream  : {STREAM_CSV_PATH}")
    print(f"Bloques limpios       : {len(blocks_clean):,} filas")
    print(f"  - Distribución clase: {blocks_clean['clase_operacional'].value_counts().to_dict()}")
    print(f"  - Alertas dominio   : {int(blocks_clean['alerta_dominio'].sum()):,} bloques")
    print(f"Sondajes simulados    : {len(sondajes):,} lecturas en {sondajes['hole_id'].nunique()} sondajes")
    print(f"Diagrafías limpias    : {len(well_logs_clean):,} filas (PE faltante: {int(well_logs_clean['pe_faltante'].sum())})")


if __name__ == "__main__":
    main()
