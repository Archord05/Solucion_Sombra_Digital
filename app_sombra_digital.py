"""
Panel Interactivo del Gemelo / Sombra Digital Explicable (Etapa 2 - TIC en Procesos Mineros, UCN).

Ejecutar con:
    python -m streamlit run app_sombra_digital.py
"""

import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from motor_nodos import (
    FEATURES,
    clear_n6_audits,
    evaluate_scenarios,
    load_data,
    load_n6_audits,
    run_node_pipeline,
    run_sensitivity_grid,
    save_n6_audit,
    train_engine,
)
from simulador_bidireccional import MQTT_AVAILABLE, run_bidirectional_simulation

st.set_page_config(
    page_title="Sombra Digital Explicable | 6 Nodos de Pensamiento (ISA-95)",
    layout="wide",
)

FEATURE_LABELS = {
    "clays": "Arcillas (%)",
    "chalcocite": "Calcosina (%)",
    "bornite": "Bornita (%)",
    "chalcopyrite": "Calcopirita (%)",
    "tennantite": "Tennantita (%)",
    "molibdenite": "Molibdenita (%)",
    "pyrite": "Pirita (%)",
    "rec": "Recuperación Metalúrgica (%)",
    "bwi": "Dureza Bond - BWI (kWh/t)",
}


@st.cache_resource
def init_system():
    bloques_train, sondajes = load_data()
    engine = train_engine(bloques_train)
    return engine, sondajes


@st.cache_data(show_spinner=False)
def cached_sensitivity(_engine, _sondajes, icd_threshold: float):
    return run_sensitivity_grid(_engine, _sondajes, icd_threshold=icd_threshold)


engine, sondajes_df = init_system()

# --- ENCABEZADO PRINCIPAL ---
st.title("Sombra Digital Explicable con Extensión Bidireccional Simulada: Monitoreo de Sondajes y Ley de Bloques")
st.markdown(
    f"""
    Plataforma de **6 Nodos de Pensamiento** bajo **ISA-95** (**Nivel 0–2 Terreno ↔ Nivel 3–4 Operaciones**) que abre la "caja negra" mediante **TreeSHAP**, validación estequiométrica, auditoría inversa (**Nodo 6**) y **extensión de control bidireccional simulado en SimPy/MQTT**.  
    **Motor activo:** `XGBoost + SHAP` entrenado en **{engine.device.upper()}** ({engine.train_time_s} s sobre {engine.n_train_blocks:,} bloques sin fuga espacial) · **Equipo N° 3 (UCN)**.
    """
)

# --- SIDEBAR: CONTROLES DE SIMULACIÓN ---
st.sidebar.header("Controles Operacionales (Nivel 2)")
st.sidebar.caption("Configura fallas de sensores en faena y el umbral de control de la Sombra Digital.")
noise_level = st.sidebar.slider("Ruido en sensores de terreno (σ)", 0.0, 1.0, 0.45, 0.05)
missing_rate = st.sidebar.slider("Datos perdidos / desconexión (%)", 0, 40, 15, 1) / 100.0
icd_threshold = st.sidebar.slider("Umbral mínimo ICD (Nodo 1–4)", 0.60, 0.95, 0.80, 0.05)
holes_sorted = sorted(sondajes_df["hole_id"].unique())
default_hole_idx = holes_sorted.index("DH_-510_-380") if "DH_-510_-380" in holes_sorted else 0
selected_hole = st.sidebar.selectbox(
    "Sondaje en monitoreo activo", holes_sorted, index=default_hole_idx
)

st.sidebar.divider()
st.sidebar.subheader("Conectividad MQTT (Opcional)")
use_mqtt = st.sidebar.checkbox("Publicar telemetría y consignas vía MQTT", value=False, disabled=not MQTT_AVAILABLE)
mqtt_host = st.sidebar.text_input("Broker MQTT Host", value="localhost", disabled=not use_mqtt)
mqtt_port = st.sidebar.number_input("Puerto MQTT", value=1883, step=1, disabled=not use_mqtt)

# Evaluación ÚNICA y sincronizada para todas las pestañas (corrige bug de doble perturbación)
df_eval, perturbed_all, kpis = evaluate_scenarios(
    engine, sondajes_df, noise_level=noise_level, missing_rate=missing_rate, icd_threshold=icd_threshold
)

# --- PESTAÑAS DE DEMOSTRACIÓN ---
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. KPIs y Escenarios (A vs B)",
        "2. Streaming Bidireccional (SimPy/MQTT)",
        "3. Inspección 6 Nodos + SHAP",
        "4. Nodo 6: Auditoría Inversa (SQLite)",
        "5. Sensibilidad y Límites",
    ]
)

# =====================================================================
# TAB 1: KPIs Y COMPARACIÓN ESCENARIO A VS ESCENARIO B
# =====================================================================
with tab1:
    st.subheader("Indicadores Clave de Desempeño (KPI Operacionales)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "KPI 1 · Trazabilidad (TTC)",
        f"{kpis['trazabilidad_pct']}%",
        "Meta: 100% (Ruta N1→N5)",
    )
    c2.metric(
        "KPI 2 · Errores Interceptados (IIC)",
        f"{kpis['incertidumbre_controlada_pct']}%",
        f"{kpis['errores_interceptados_b']}/{kpis['errores_totales_a']} errores retenidos en N4",
    )
    c3.metric(
        "KPI 3 · Latencia E2E (LDT)",
        f"{kpis['latencia_media_ms']} ms",
        "Meta: < 3000 ms (N1→N5 real)",
    )
    c4.metric(
        "KPI 4 · Exactitud Validada / PPA",
        f"{kpis['acc_sombra_validada_pct']:.1f}%",
        f"F1: {kpis['f1_sombra_validada']*100:.1f}% (+{(kpis['f1_sombra_validada'] - kpis['f1_caja_negra'])*100:.1f} pts) | PPA N6: {kpis['ppa_post_n6_pct']}%",
    )

    st.divider()
    st.subheader("Escenario A (Caja Negra) vs. Escenario B (Sombra / Gemelo 6 Nodos)")
    col_g1, col_g2, col_g3 = st.columns([1, 1, 1.7])

    with col_g1:
        f1_df = pd.DataFrame(
            {
                "Sistema": ["Caja Negra (A)", "6 Nodos Validados (B)"],
                "F1-Macro (%)": [
                    round(kpis["f1_caja_negra"] * 100, 1),
                    round(kpis["f1_sombra_validada"] * 100, 1),
                ],
            }
        )
        fig_f1 = px.bar(
            f1_df,
            x="Sistema",
            y="F1-Macro (%)",
            color="Sistema",
            text_auto=".1f",
            color_discrete_map={"Caja Negra (A)": "#94a3b8", "6 Nodos Validados (B)": "#16a34a"},
            title="Precisión de Clasificación (↑ Mejor)",
        )
        fig_f1.update_layout(showlegend=False, yaxis_range=[0, 108])
        st.plotly_chart(fig_f1, use_container_width=True)

    with col_g2:
        rmse_df = pd.DataFrame(
            {
                "Sistema": ["Caja Negra (A)", "6 Nodos Validados (B)"],
                "RMSE (% Cu)": [kpis["rmse_caja_negra"], kpis["rmse_sombra_validada"]],
            }
        )
        fig_rmse = px.bar(
            rmse_df,
            x="Sistema",
            y="RMSE (% Cu)",
            color="Sistema",
            text_auto=".4f",
            color_discrete_map={"Caja Negra (A)": "#ef4444", "6 Nodos Validados (B)": "#2563eb"},
            title="Error Estimación Ley Cu (↓ Mejor)",
        )
        fig_rmse.update_layout(showlegend=False)
        st.plotly_chart(fig_rmse, use_container_width=True)

    with col_g3:
        hole_df = df_eval[df_eval["hole_id"] == selected_hole].sort_values("step_orden")
        fig_hole = go.Figure()
        fig_hole.add_trace(
            go.Scatter(
                x=hole_df["step_orden"],
                y=hole_df["cu_real"],
                mode="lines",
                name="Ley Real Cu (%)",
                line=dict(color="#64748b", dash="dot"),
            )
        )
        fig_hole.add_trace(
            go.Scatter(
                x=hole_df["step_orden"],
                y=hole_df["cu_pred"],
                mode="lines+markers",
                name="Estimación IA (N2)",
                line=dict(color="#2563eb"),
            )
        )
        alert_pts = hole_df[hole_df["estado_validacion"] != "Valido"]
        if not alert_pts.empty:
            fig_hole.add_trace(
                go.Scatter(
                    x=alert_pts["step_orden"],
                    y=alert_pts["cu_pred"],
                    mode="markers",
                    marker=dict(size=11, color="#dc2626", symbol="x"),
                    name="Lectura Retenida (N4)",
                    text=alert_pts["banderas"].apply(lambda b: "; ".join(b)),
                    hovertemplate="Paso %{x}<br>Cu Est: %{y:.3f}%<br>Motivo: %{text}<extra></extra>",
                )
            )
        fig_hole.add_hline(y=0.30, line_dash="dash", line_color="#16a34a", annotation_text="Corte Mineral (0.30%)")
        fig_hole.add_hline(y=0.15, line_dash="dash", line_color="#f59e0b", annotation_text="Corte Transición (0.15%)")
        fig_hole.update_layout(
            title=f"Perfil de Avance — Sondaje {selected_hole} (100% sincronizado con Tab 3)",
            xaxis_title="Avance de Perforación (Paso)",
            yaxis_title="Ley de Cobre (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_hole, use_container_width=True)


# =====================================================================
# TAB 2: STREAMING AUTOMÁTICO Y BUCLE BIDIRECCIONAL (SIMPY + MQTT)
# =====================================================================
with tab2:
    st.subheader("Simulación de Flujo Continuo y Bucle Bidireccional (Nivel 0–2 ↔ Nivel 3–4)")
    st.markdown(
        """
        Esta vista demuestra la **extensión de control bidireccional simulada (`Físico ↔ Digital`)** sobre el núcleo de Sombra Digital mediante eventos discretos en **SimPy**:  
        - **Lazo Abierto (Sombra Digital base / sin retorno):** el sensor opera con ruido/desconexión constante sin corrección automática.  
        - **Lazo Cerrado (Extensión Bidireccional Simulada):** cuando el **Nodo 5** detecta `CMD_RECALIBRAR_SENSOR` o `CMD_REDUCIR_AVANCE_REMUESTREO`, devuelve la consigna automáticamente al simulador físico, reduciendo la deriva del sensor y mejorando la calidad (`ICD`) y la precisión en los pasos siguientes.
        """
    )

    col_btn1, col_btn2 = st.columns([1.2, 2.5])
    animar = col_btn1.checkbox("Animar streaming paso a paso en vivo", value=False)
    run_sim = col_btn2.button("Ejecutar Simulación Bidireccional (SimPy)", type="primary")

    hole_clean = sondajes_df[sondajes_df["hole_id"] == selected_hole].copy()
    if run_sim or f"sim_closed_{selected_hole}_{noise_level}_{missing_rate}" not in st.session_state:
        df_open, sum_open = run_bidirectional_simulation(
            engine,
            hole_clean,
            noise_level=noise_level,
            missing_rate=missing_rate,
            icd_threshold=icd_threshold,
            enable_bidirectional=False,
            use_mqtt=False,
            persist_to_db=False,
        )
        df_closed, sum_closed = run_bidirectional_simulation(
            engine,
            hole_clean,
            noise_level=noise_level,
            missing_rate=missing_rate,
            icd_threshold=icd_threshold,
            enable_bidirectional=True,
            use_mqtt=use_mqtt,
            mqtt_host=mqtt_host,
            mqtt_port=int(mqtt_port),
            persist_to_db=True,
        )
        st.session_state[f"sim_open_{selected_hole}_{noise_level}_{missing_rate}"] = (df_open, sum_open)
        st.session_state[f"sim_closed_{selected_hole}_{noise_level}_{missing_rate}"] = (df_closed, sum_closed)
    else:
        df_open, sum_open = st.session_state[f"sim_open_{selected_hole}_{noise_level}_{missing_rate}"]
        df_closed, sum_closed = st.session_state[f"sim_closed_{selected_hole}_{noise_level}_{missing_rate}"]

    if animar and run_sim:
        prog = st.progress(0, text="Transmitiendo telemetría SimPy (Nivel 2 ↔ Nivel 3)...")
        live_box = st.empty()
        for k in range(1, len(df_closed) + 1):
            r_cur = df_closed.iloc[k - 1]
            prog.progress(k / len(df_closed), text=f"Paso {r_cur['step_orden']} | t={r_cur['sim_time_s']}s | Comando: {r_cur['comando_retorno']}")
            live_box.info(
                f"**[t={r_cur['sim_time_s']}s · Paso {r_cur['step_orden']}]** ICD={r_cur['icd']:.2f} | "
                f"Pred: `{r_cur['clase_pred']}` ({r_cur['cu_pred']:.3f}% Cu) | "
                f"**Retorno Digital→Físico:** `{r_cur['comando_retorno']}` → {r_cur['efecto_fisico']}"
            )
            time.sleep(0.08)
        prog.empty()

    # Métricas comparativas Lazo Abierto vs Bidireccional
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "ICD Promedio (Bidireccional)",
        f"{sum_closed['icd_promedio']:.3f}",
        f"{sum_closed['icd_promedio'] - sum_open['icd_promedio']:+.3f} vs Lazo Abierto",
    )
    m2.metric(
        "Precisión en Sondaje (%)",
        f"{sum_closed['precision_pct']}%",
        f"{sum_closed['precision_pct'] - sum_open['precision_pct']:+.1f} pts vs Lazo Abierto",
    )
    m3.metric(
        "Error Medio Ley Cu (MAE)",
        f"{sum_closed['mae_cu']:.4f}%",
        f"{sum_closed['mae_cu'] - sum_open['mae_cu']:+.4f}% (↓ mejor)",
        delta_color="inverse",
    )
    m4.metric(
        "Consignas de Retorno Enviadas",
        f"{sum_closed['recalibraciones_enviadas'] + sum_closed['remuestreos_enviados']}",
        f"{sum_closed['recalibraciones_enviadas']} recalibraciones · {sum_closed['remuestreos_enviados']} re-muestreos",
    )

    # Gráfico comparativo ICD y Error en el tiempo
    cg1, cg2 = st.columns(2)
    with cg1:
        fig_icd = go.Figure()
        fig_icd.add_trace(go.Scatter(x=df_open["step_orden"], y=df_open["icd"], mode="lines+markers", name="Lazo Abierto (Sin retorno)", line=dict(color="#94a3b8", dash="dot")))
        fig_icd.add_trace(go.Scatter(x=df_closed["step_orden"], y=df_closed["icd"], mode="lines+markers", name="Gemelo Bidireccional (Con recalibración)", line=dict(color="#16a34a", width=2.5)))
        fig_icd.add_hline(y=icd_threshold, line_dash="dash", line_color="#dc2626", annotation_text=f"Umbral ICD ({icd_threshold})")
        fig_icd.update_layout(title="Evolución de Calidad del Dato (ICD) por Avance", xaxis_title="Paso de Perforación", yaxis_title="ICD (0–1)", yaxis_range=[0.3, 1.05])
        st.plotly_chart(fig_icd, use_container_width=True)

    with cg2:
        fig_err = go.Figure()
        fig_err.add_trace(go.Scatter(x=df_open["step_orden"], y=df_open["error_cu_abs"], mode="lines", name="Error |ΔCu| Lazo Abierto", line=dict(color="#ef4444", dash="dot")))
        fig_err.add_trace(go.Scatter(x=df_closed["step_orden"], y=df_closed["error_cu_abs"], mode="lines", name="Error |ΔCu| Bidireccional", line=dict(color="#2563eb", width=2.5)))
        fig_err.update_layout(title="Error Absoluto de Estimación Cu (%) por Avance", xaxis_title="Paso de Perforación", yaxis_title="Error Absoluto |Cu_real - Cu_pred| (%)")
        st.plotly_chart(fig_err, use_container_width=True)

    st.markdown("#### Bitácora de Consignas Digital → Físico (Persistida en SQLite)")
    st.dataframe(
        df_closed[["sim_time_s", "step_orden", "icd", "clase_pred", "cu_pred", "decision_n5", "comando_retorno", "efecto_fisico", "rop_pct"]],
        use_container_width=True,
        hide_index=True,
    )


# =====================================================================
# TAB 3: INSPECCIÓN DE LOS 6 NODOS + GRÁFICO SHAP (100% SINCRONIZADO)
# =====================================================================
with tab3:
    st.subheader("Flujo Auditable en los 5 Nodos hacia Adelante (N1 → N5) y Atribución SHAP")
    hole_pert = perturbed_all[perturbed_all["hole_id"] == selected_hole].sort_values("step_orden")
    selected_step = st.selectbox(
        "Selecciona el paso del sondaje a inspeccionar:",
        hole_pert["step_orden"].tolist(),
        key="tab3_step",
    )

    row_orig = hole_pert[hole_pert["step_orden"] == selected_step].iloc[0]
    trace_orig = run_node_pipeline(engine, row_orig, icd_threshold=icd_threshold)

    n1, n2, n3, n4, n5 = st.columns(5)
    with n1:
        st.markdown("#### N1 · Calidad Dato")
        st.caption("Nivel 2 (Borde / SCADA)")
        st.metric("Índice ICD", f"{trace_orig['icd']:.2f}")
        if trace_orig["missing_cols"]:
            st.error(f"Faltan: {', '.join(FEATURE_LABELS[c].split(' (')[0] for c in trace_orig['missing_cols'])}")
        else:
            st.success("Sensores completos")

    with n2:
        st.markdown("#### N2 · Inferencia IA")
        st.caption("Nivel 3 (XGBoost)")
        st.metric("Ley Cu Estimada", f"{trace_orig['cu_pred']:.3f}%")
        st.info(f"Pred: **{trace_orig['clase_pred']}** (Real: {trace_orig['clase_real']})")

    with n3:
        st.markdown("#### N3 · Causa (SHAP)")
        st.caption("Nivel 3 (Explicabilidad)")
        for feat, val in trace_orig["top_drivers"]:
            nombre = FEATURE_LABELS[feat].split(" (")[0]
            signo = ":green[**(+)**]" if val >= 0 else ":red[**(-)**]"
            st.write(f"{signo} **{nombre}:** `{val:+.3f}%`")

    with n4:
        st.markdown("#### N4 · Reglas y Riesgo")
        st.caption("Nivel 3 (Dominio)")
        st.metric("Confianza", f"{trace_orig['confianza_pct']}%")
        if trace_orig["banderas"]:
            st.warning(" · ".join(trace_orig["banderas"]))
        else:
            st.success("Coherente con geología")

    with n5:
        st.markdown("#### N5 · Decisión + Retorno")
        st.caption("Nivel 3–4 (Operación)")
        if "Retener" in trace_orig["decision"]:
            st.error(f"**{trace_orig['decision']}**")
        else:
            st.success(f"**{trace_orig['decision']}**")
        st.caption(f"Consigna: `{trace_orig['comando_retorno']}`")
        st.caption(f"Cu teórico sulfuros: {trace_orig['cu_teorico']:.3f}%")

    shap_named = {FEATURE_LABELS[k]: v for k, v in trace_orig["shap_dict"].items()}
    shap_s = pd.Series(shap_named).sort_values()
    colors_shap = ["#16a34a" if v >= 0 else "#dc2626" for v in shap_s.values]

    fig_shap = go.Figure(
        go.Bar(
            x=shap_s.values,
            y=shap_s.index,
            orientation="h",
            marker_color=colors_shap,
            text=[f"{v:+.4f}%" for v in shap_s.values],
            textposition="outside",
        )
    )
    fig_shap.update_layout(
        title=f"Atribución Causal Local TreeSHAP (Paso {selected_step} · Sondaje {selected_hole})",
        xaxis_title="Impacto en la Ley Cu (%) — Verde: aumenta | Rojo: reduce",
        yaxis_title="Variable mineralógica / geometalúrgica",
        height=380,
    )
    st.plotly_chart(fig_shap, use_container_width=True)


# =====================================================================
# TAB 4: NODO 6 — AUDITORÍA INVERSA (BACKTRACKING) CON PERSISTENCIA
# =====================================================================
with tab4:
    st.subheader("Nodo 6: Revisión Inversa (N5 → N1) y Bitácora Persistente en SQLite")
    st.markdown(
        f"Auditando actualmente el **Paso {selected_step}** del sondaje **{selected_hole}** (seleccionable en Tab 3). "
        "Corrige cualquier lectura defectuosa y guarda la auditoría para actualizar el **KPI 4 (PPA)**."
    )

    edited_row = row_orig.copy()
    cols_edit = st.columns(3)
    for idx, feat in enumerate(FEATURES):
        val = row_orig[feat]
        is_nan = pd.isna(val)
        default_val = float(engine.medians[feat]) if is_nan else float(val)
        label = f"[!] {FEATURE_LABELS[feat]} [SIN SEÑAL]" if is_nan else FEATURE_LABELS[feat]
        edited_row[feat] = cols_edit[idx % 3].number_input(
            label,
            value=default_val,
            min_value=0.0,
            format="%.4f",
            key=f"n6_{selected_hole}_{selected_step}_{feat}",
        )

    motivo_txt = st.text_input("Motivo de auditoría geológica:", value="Corrección de sensor con ruido / dato faltante en N1")
    col_a1, col_a2 = st.columns([1.2, 1])
    if col_a1.button("Re-evaluar y Guardar Auditoría N6 en SQLite", type="primary"):
        trace_new = run_node_pipeline(engine, edited_row, icd_threshold=icd_threshold)
        save_n6_audit(trace_orig, trace_new, motivo=motivo_txt)

        comp_n6 = pd.DataFrame(
            [
                {
                    "Estado": "1. Original (con falla/ruido)",
                    "N1 · ICD": trace_orig["icd"],
                    "N2 · Clase": trace_orig["clase_pred"],
                    "N2 · Ley Cu (%)": trace_orig["cu_pred"],
                    "N4 · Confianza (%)": trace_orig["confianza_pct"],
                    "N5 · Decisión": trace_orig["decision"],
                },
                {
                    "Estado": "2. Auditado (tras N6)",
                    "N1 · ICD": trace_new["icd"],
                    "N2 · Clase": trace_new["clase_pred"],
                    "N2 · Ley Cu (%)": trace_new["cu_pred"],
                    "N4 · Confianza (%)": trace_new["confianza_pct"],
                    "N5 · Decisión": trace_new["decision"],
                },
            ]
        )
        st.dataframe(comp_n6, use_container_width=True, hide_index=True)
        delta_cu = trace_new["cu_pred"] - trace_orig["cu_pred"]
        st.success(
            f"Auditoría guardada en SQLite. Decisión: **'{trace_orig['decision']}' → '{trace_new['decision']}'** (Δ Ley Cu: {delta_cu:+.4f}%)."
        )

    if col_a2.button("Limpiar Bitácora N6"):
        clear_n6_audits()
        st.rerun()

    st.markdown("#### Historial Persistido de Auditorías Inversas (`bitacora_auditoria_n6`)")
    audits_hist = load_n6_audits()
    if audits_hist.empty:
        st.info("Aún no hay auditorías N6 registradas. Edita un valor arriba y presiona 'Re-evaluar y Guardar'.")
    else:
        st.dataframe(audits_hist, use_container_width=True, hide_index=True)


# =====================================================================
# TAB 5: ANÁLISIS DE SENSIBILIDAD Y LÍMITES DEL MODELO
# =====================================================================
with tab5:
    st.subheader("Análisis de Sensibilidad y Límites Operacionales del Modelo (Ruido × Datos Perdidos)")
    st.caption(
        "Barrido sistemático de 30 combinaciones (6 niveles de ruido σ × 5 tasas de pérdida de datos) para cuantificar "
        "cuánto resiste el modelo antes de degradarse y dónde se justifica la retención preventiva en N4."
    )

    with st.spinner("Calculando matriz de sensibilidad (30 escenarios)..."):
        sens_df = cached_sensitivity(engine, sondajes_df, icd_threshold=icd_threshold)

    p_f1 = sens_df.pivot(index="ruido_sigma", columns="datos_perdidos_pct", values="f1_sombra_pct")
    p_gain = sens_df.pivot(index="ruido_sigma", columns="datos_perdidos_pct", values="ganancia_f1_pts")
    p_ret = sens_df.pivot(index="ruido_sigma", columns="datos_perdidos_pct", values="tasa_retencion_pct")

    cs1, cs2 = st.columns(2)
    with cs1:
        fig_hm1 = px.imshow(
            p_f1,
            text_auto=".1f",
            color_continuous_scale="YlGn",
            labels=dict(x="Datos Perdidos (%)", y="Ruido Sensores (σ)", color="F1 (%)"),
            title="Precisión F1 Sombra Validada (%) — Zonas de Operación Segura",
            aspect="auto",
        )
        st.plotly_chart(fig_hm1, use_container_width=True)

    with cs2:
        fig_hm2 = px.imshow(
            p_gain,
            text_auto="+.1f",
            color_continuous_scale="Blues",
            labels=dict(x="Datos Perdidos (%)", y="Ruido Sensores (σ)", color="Δ F1 (pts)"),
            title="Ganancia de Precisión vs. Caja Negra (puntos porcentuales)",
            aspect="auto",
        )
        st.plotly_chart(fig_hm2, use_container_width=True)

    # Identificación automática del límite operacional de degradación
    crit_noise = sens_df[sens_df["f1_sombra_pct"] < 75.0]
    crit_miss = sens_df[sens_df["tasa_retencion_pct"] >= 40.0]
    if not crit_noise.empty or not crit_miss.empty:
        sigma_lim = crit_noise["ruido_sigma"].min() if not crit_noise.empty else sens_df["ruido_sigma"].max()
        miss_lim = crit_miss["datos_perdidos_pct"].min() if not crit_miss.empty else sens_df["datos_perdidos_pct"].max()
        lim_msg = (
            f"A partir de **Ruido σ ≥ {sigma_lim:.1f}** (donde el F1 validado cae bajo 75%: {crit_noise['f1_sombra_pct'].min():.1f}%–{crit_noise['f1_sombra_pct'].max():.1f}%) "
            f"o **Datos Perdidos ≥ {miss_lim}%** (donde la retención preventiva alcanza {crit_miss['tasa_retencion_pct'].min():.1f}%–{sens_df['tasa_retencion_pct'].max():.1f}%), "
            "se alcanza el **límite operacional del modelo**: el sistema frena decisiones automáticas de ley y exige recalibración física obligatoria (bucle bidireccional) y auditoría inversa N6."
        )
    else:
        lim_msg = "En el umbral ICD actual, el modelo se mantiene sobre 75% de F1 y bajo 40% de retención con ganancia positiva consistente."
    st.warning(f"**Diagnóstico de Límites del Modelo:** {lim_msg}")
    st.dataframe(sens_df, use_container_width=True, hide_index=True)
