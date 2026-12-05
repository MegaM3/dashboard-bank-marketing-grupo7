"""Dashboard: priorización de llamadas para campañas de depósitos a plazo.

Solemne III - Introducción a la Ciencia de Datos (Grupo 7).
Reproduce el modelo final del cuaderno (Cuaderno 1): misma muestra, semilla,
variables, hiperparámetros y regla de umbral.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# ---------------------------------------------------------------- configuración
GRUPO = 7
URL_DATOS = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
URL_FICHA = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
URL_COLAB = "https://colab.research.google.com/drive/1BNKhnuqUo_2VWde5Y66HOc-0Cz8LrKvA?usp=sharing"
RECALL_META, PRECISION_META = 0.60, 0.25
CATEGORICAS = ["job", "marital", "education", "poutcome"]
AZUL, GRIS, ROJO = "#1f3b57", "#9aa5b1", "#c0392b"

st.set_page_config(page_title="Priorización de llamadas - Bank Marketing", page_icon=":material/support_agent:", layout="wide")


def num(x, d=4):
    """Formato con coma decimal."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def miles(n):
    """Entero con punto como separador de miles."""
    return f"{int(round(n)):,}".replace(",", ".")


def pct(x, d=1):
    return num(100 * x, d) + "\u00a0%"


# ---------------------------------------------------------------- datos y modelo
@st.cache_data(show_spinner=False)
def cargar_datos() -> pd.DataFrame:
    """Lee bank-full.csv (UCI). Si existe una copia local junto a app.py, la usa."""
    local = Path(__file__).parent / "bank-full.csv"
    if local.exists():
        return pd.read_csv(local, sep=";")
    with urllib.request.urlopen(URL_DATOS, timeout=90) as r:
        externo = zipfile.ZipFile(io.BytesIO(r.read()))
    interno = zipfile.ZipFile(io.BytesIO(externo.read("bank.zip")))
    with interno.open("bank-full.csv") as f:
        return pd.read_csv(f, sep=";")


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Preparación de la celda 12: sin duration, contact, campaign, day ni month."""
    d = df.drop(columns=["duration", "contact", "campaign", "day", "month"]).copy()
    d["poutcome"] = d["poutcome"].replace("unknown", "sin_campana_previa")
    for c in ["default", "housing", "loan", "y"]:
        if c in d.columns:
            d[c] = (d[c] == "yes").astype(int)
    return pd.get_dummies(d, columns=CATEGORICAS, dtype=int)


def nuevas_variables(d: pd.DataFrame) -> pd.DataFrame:
    """Variables creadas con IA (celda 15)."""
    d = d.copy()
    d["edad_extrema"] = ((d["age"] < 30) | (d["age"] >= 60)).astype(int)
    d["log_balance"] = np.sign(d["balance"]) * np.log1p(d["balance"].abs())
    d["sin_creditos"] = ((d["default"] == 0) & (d["housing"] == 0) & (d["loan"] == 0)).astype(int)
    return d


def umbral_para_recall(y_real, proba, recall_min=RECALL_META):
    """Umbral de mayor precisión que logra recall >= recall_min (celda 21)."""
    prec, rec, umb = precision_recall_curve(y_real, proba)
    validos = rec[:-1] >= recall_min
    return float(umb[np.argmax(np.where(validos, prec[:-1], -1))])


@st.cache_resource(show_spinner=False)
def entrenar():
    df = cargar_datos()
    muestra, _ = train_test_split(df, train_size=0.8, stratify=df["y"], random_state=GRUPO)
    datos = preparar(muestra)
    x_base, y = datos.drop(columns=["y"]), datos["y"]
    x_tr_b, x_te_b, y_tr, y_te = train_test_split(x_base, y, test_size=0.30, stratify=y, random_state=GRUPO)
    x_tr, x_te = nuevas_variables(x_tr_b), nuevas_variables(x_te_b)

    modelo = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                                    class_weight="balanced_subsample", random_state=GRUPO, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRUPO)
    proba_cv = cross_val_predict(modelo, x_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    umbral = umbral_para_recall(y_tr, proba_cv)
    modelo.fit(x_tr, y_tr)

    crudo_te = muestra.loc[x_te.index]
    opciones = {c: sorted(df[c].unique().tolist()) for c in ["job", "marital", "education"]}
    return {
        "modelo": modelo,
        "columnas": list(x_tr.columns),
        "umbral": umbral,
        "y_te": y_te.to_numpy(),
        "proba_te": modelo.predict_proba(x_te)[:, 1],
        "crudo_te": crudo_te.reset_index(drop=True),
        "importancias": pd.Series(modelo.feature_importances_, index=x_tr.columns).sort_values(ascending=False),
        "opciones": opciones,
        "n_total": len(df), "n_muestra": len(muestra), "n_train": len(x_tr), "n_test": len(x_te),
    }


def metricas(y, proba, u):
    pred = (proba >= u).astype(int)
    hay_pos = y.sum() > 0
    return {
        "n": len(y), "positivos": int(y.sum()), "llamadas": int(pred.sum()),
        "capturados": int(((pred == 1) & (y == 1)).sum()),
        "recall": recall_score(y, pred, zero_division=0) if hay_pos else np.nan,
        "precision": precision_score(y, pred, zero_division=0) if pred.sum() else np.nan,
        "f1": f1_score(y, pred, zero_division=0) if hay_pos else np.nan,
        "ap": average_precision_score(y, proba) if 0 < y.sum() < len(y) else np.nan,
        "exactitud": accuracy_score(y, pred),
        "tasa_base": y.mean() if len(y) else np.nan,
        "cm": confusion_matrix(y, pred, labels=[0, 1]),
    }


def transformar_registro(crudo: pd.DataFrame, columnas) -> pd.DataFrame:
    """Aplica al registro nuevo la misma preparación del entrenamiento."""
    d = crudo.copy()
    d["poutcome"] = d["poutcome"].replace("unknown", "sin_campana_previa")
    for c in ["default", "housing", "loan"]:
        d[c] = (d[c] == "yes").astype(int)
    d = pd.get_dummies(d, columns=CATEGORICAS, dtype=int)
    d = nuevas_variables(d)
    return d.reindex(columns=columnas, fill_value=0)


# ---------------------------------------------------------------- etiquetas
TRABAJOS = {"admin.": "Administrativo", "blue-collar": "Obrero", "entrepreneur": "Emprendedor",
            "housemaid": "Trabajador/a de casa particular", "management": "Gerencia", "retired": "Jubilado/a",
            "self-employed": "Independiente", "services": "Servicios", "student": "Estudiante",
            "technician": "Técnico", "unemployed": "Desempleado/a", "unknown": "Desconocido"}
ESTADO_CIVIL = {"married": "Casado/a", "single": "Soltero/a", "divorced": "Divorciado/a o viudo/a"}
EDUCACION = {"primary": "Básica", "secondary": "Media", "tertiary": "Superior", "unknown": "Desconocida"}
POUTCOME = {"unknown": "Sin campaña previa", "success": "Éxito", "failure": "Fracaso", "other": "Otro"}
SEGMENTOS = {
    "Todos los clientes": lambda d: np.ones(len(d), bool),
    "Con éxito en la campaña anterior": lambda d: (d["poutcome"] == "success").to_numpy(),
    "Sin campaña previa": lambda d: (d["poutcome"] == "unknown").to_numpy(),
    "Sin créditos (hipotecario, consumo ni mora)": lambda d: ((d["default"] == "no") & (d["housing"] == "no") & (d["loan"] == "no")).to_numpy(),
    "Con algún crédito": lambda d: ~((d["default"] == "no") & (d["housing"] == "no") & (d["loan"] == "no")).to_numpy(),
    "Edad < 30 o ≥ 60 años": lambda d: ((d["age"] < 30) | (d["age"] >= 60)).to_numpy(),
    "Edad entre 30 y 59 años": lambda d: ((d["age"] >= 30) & (d["age"] < 60)).to_numpy(),
}

# ---------------------------------------------------------------- carga
st.title("¿A quién llamar primero? Priorización de clientes para depósitos a plazo")
st.caption("Solemne III · Introducción a la Ciencia de Datos · Grupo 7 · Datos: Bank Marketing (UCI)")

try:
    with st.spinner("Descargando los datos de UCI y entrenando el modelo (solo la primera vez, puede tardar 1 a 2 minutos)…"):
        R = entrenar()
except Exception as e:  # sin conexión o archivo inválido
    st.error("No se pudieron cargar los datos de UCI. Revise la conexión a internet o coloque el archivo "
             f"**bank-full.csv** en la misma carpeta que app.py y vuelva a cargar la página.\n\nDetalle: {e}")
    st.stop()

UMBRAL_MODELO = R["umbral"]
base = metricas(R["y_te"], R["proba_te"], UMBRAL_MODELO)

# ---------------------------------------------------------------- controles (barra lateral)
with st.sidebar:
    st.header(":material/tune: Controles de exploración")
    umbral = st.slider("Umbral de decisión (puntaje mínimo para llamar)", min_value=0.05, max_value=0.95,
                       value=float(round(UMBRAL_MODELO, 4)), step=0.0001, format="%.4f", key="umbral",
                       help=f"El umbral del modelo ({num(UMBRAL_MODELO)}) se eligió en entrenamiento como el de mayor "
                            "precisión que logra recall ≥ 0,60. Bajarlo llama a más clientes; subirlo, a menos.")
    st.button("Restablecer umbral del modelo",
              on_click=lambda: st.session_state.update(umbral=float(round(UMBRAL_MODELO, 4))))
    segmento = st.selectbox("Segmento de clientes", list(SEGMENTOS), index=0,
                            help="Filtra el conjunto de prueba para ver cómo funciona el modelo en cada grupo.")
    st.divider()
    st.markdown(f"[Ficha del dataset en UCI]({URL_FICHA})  \n[Cuaderno del análisis (Colab)]({URL_COLAB})")

tab_res, tab_exp, tab_cli, tab_mod = st.tabs([":material/dashboard: Resumen", ":material/query_stats: Explorar resultados",
                                              ":material/person_search: Evaluar un cliente",
                                              ":material/model_training: Modelo y limitaciones"])

# ---------------------------------------------------------------- 1. Resumen
with tab_res:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Contexto")
        st.markdown(
            "Un banco portugués ofrece depósitos a plazo mediante campañas de telemarketing: sus ejecutivos "
            "contactan a miles de clientes, pero solo cerca del **12\u00a0%** contrata. Este dashboard apoya al "
            "**jefe de marketing** en una decisión concreta: **qué clientes incluir en la lista de llamadas de la "
            "próxima campaña y en qué orden contactarlos**.")
        st.markdown(
            "El modelo (random forest) asigna a cada cliente un **puntaje** a partir de información disponible "
            "**antes de iniciar la campaña**: datos demográficos y financieros e historial de campañas anteriores.")
        st.markdown(
            f"**Fuente:** [Bank Marketing, UCI Machine Learning Repository]({URL_FICHA}) "
            "(S. Moro, P. Rita y P. Cortez; campañas reales de mayo de 2008 a noviembre de 2010). "
            f"Se usó una muestra estratificada del 80 % ({miles(R['n_muestra'])} de {miles(R['n_total'])} clientes, semilla 7)"
            f" y una partición 70/30: {miles(R['n_train'])} para entrenar y {miles(R['n_test'])} para evaluar.")
    with c2:
        st.subheader("Hallazgo principal")
        azar = base["capturados"] / base["tasa_base"] if base["tasa_base"] else np.nan
        ahorro = 1 - base["llamadas"] / azar if azar else np.nan
        st.success(
            f"Llamando solo al **{pct(base['llamadas'] / base['n'])}** de los clientes (los de mayor puntaje), "
            f"el modelo capta al **{pct(base['recall'])}** de quienes suscriben ({miles(base['capturados'])} de "
            f"{miles(base['positivos'])}). Al azar se necesitarían unas {miles(azar)} llamadas para lograr lo mismo: "
            f"el modelo ahorra cerca de un **{pct(ahorro, 0)}** de las llamadas.")
        st.info("**Implicación para la decisión:** ordenar la lista de llamadas por puntaje permite concentrar a los "
                "ejecutivos en los clientes con más opciones de contratar, sobre todo quienes tuvieron éxito en una "
                "campaña anterior. Antes de aplicarlo conviene un piloto con grupo de control.")

    st.subheader("Desempeño del modelo en el conjunto de prueba")
    st.caption(f"Umbral del modelo: {num(UMBRAL_MODELO)} · {miles(base['n'])} clientes no usados en el entrenamiento "
               "(coincide con el Cuaderno 1, celdas 23 y 24).")
    k = st.columns(5)
    k[0].metric("Recall «suscribe»", num(base["recall"]), help="Proporción de los suscriptores que el modelo recomienda llamar. Meta: ≥ 0,60.")
    k[1].metric("Precisión «suscribe»", num(base["precision"]), help="Proporción de las llamadas recomendadas que terminan en suscripción. Meta: ≥ 0,25.")
    k[2].metric("F1 «suscribe»", num(base["f1"]), help="Media armónica entre precisión y recall.")
    k[3].metric("AP (área PR)", num(base["ap"]), help="Resume la calidad del ordenamiento en todos los umbrales. Un modelo al azar obtiene la tasa base (≈ 0,117).")
    k[4].metric("Clientes a llamar", pct(base["llamadas"] / base["n"]), help="Porcentaje de clientes con puntaje mayor o igual al umbral.")

    criterio = pd.DataFrame({
        "Criterio de éxito (definido antes del análisis)": ["Recall de «suscribe» ≥ 0,60", "Precisión de «suscribe» ≥ 0,25", "Criterio global"],
        "Valor en prueba": [num(base["recall"]), num(base["precision"]), ""],
        "¿Se cumple?": ["Sí" if base["recall"] >= RECALL_META else "No",
                        "Sí" if base["precision"] >= PRECISION_META else f"No (faltan {num(PRECISION_META - base['precision'], 3)})",
                        "Sí" if (base["recall"] >= RECALL_META and base["precision"] >= PRECISION_META) else "Parcialmente"],
    })
    st.dataframe(criterio, hide_index=True, width="stretch")
    st.caption("La precisión queda apenas bajo la meta porque el modelo excluye información que no existe al armar la "
               "lista (número de contactos y fecha de la campaña en curso). Se prefirió un resultado algo menor obtenido "
               "de forma válida.")

# ---------------------------------------------------------------- 2. Explorar
with tab_exp:
    mascara = SEGMENTOS[segmento](R["crudo_te"])
    y_s, p_s = R["y_te"][mascara], R["proba_te"][mascara]
    st.markdown(f"**Segmento:** {segmento} · **Umbral:** {num(umbral)} · {miles(mascara.sum())} clientes de prueba, "
                f"de los cuales {miles(y_s.sum())} suscribieron ({pct(y_s.mean() if len(y_s) else 0)}).")
    if mascara.sum() < 30 or y_s.sum() == 0:
        st.warning("Este segmento tiene muy pocos clientes o ningún suscriptor; las métricas no son confiables.")
    m = metricas(y_s, p_s, umbral)
    azar_s = m["capturados"] / m["tasa_base"] if m["tasa_base"] else np.nan
    ahorro_s = 1 - m["llamadas"] / azar_s if azar_s and m["capturados"] else np.nan

    k = st.columns(5)
    k[0].metric("Recall", num(m["recall"]), delta=None if np.isnan(m["recall"]) else num(m["recall"] - RECALL_META, 3) + " vs. meta")
    k[1].metric("Precisión", num(m["precision"]), delta=None if np.isnan(m["precision"]) else num(m["precision"] - PRECISION_META, 3) + " vs. meta")
    k[2].metric("Clientes a llamar", miles(m['llamadas']), help="Clientes del segmento con puntaje ≥ umbral.")
    k[3].metric("Suscriptores captados", f"{miles(m['capturados'])} de {miles(m['positivos'])}")
    k[4].metric("Ahorro de llamadas", pct(ahorro_s, 0) if not np.isnan(ahorro_s) else "—",
                help="Llamadas que se ahorran frente a llamar al azar para captar a los mismos suscriptores.")

    g1, g2 = st.columns(2)
    with g1:
        cm = m["cm"]
        total = cm.sum() if cm.sum() else 1
        texto = [[f"{miles(v)}<br>({pct(v / total)})" for v in fila] for fila in cm]
        fig = go.Figure(go.Heatmap(z=cm, x=["No llamar", "Llamar"], y=["No suscribe", "Suscribe"],
                                   text=texto, texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig.update_layout(title="Matriz de confusión (n.º de clientes)", xaxis_title="Recomendación del modelo",
                          yaxis_title="Resultado real", yaxis_autorange="reversed", height=380, margin=dict(t=60, b=40))
        st.plotly_chart(fig, width="stretch")
        st.caption("Arriba a la derecha: llamadas sin venta. Abajo a la izquierda: suscriptores que quedarían fuera de la lista.")
    with g2:
        if y_s.sum() > 0 and len(np.unique(y_s)) > 1:
            orden = np.argsort(-p_s)
            capt = np.concatenate([[0], np.cumsum(y_s[orden]) / y_s.sum()])
            llam = np.linspace(0, 1, len(capt))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=100 * llam, y=100 * capt, mode="lines", name="Modelo", line=dict(color=AZUL, width=3)))
            fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Llamar al azar", line=dict(color=GRIS, dash="dash")))
            fig.add_trace(go.Scatter(x=[100 * m["llamadas"] / m["n"]], y=[100 * m["recall"]], mode="markers",
                                     name="Umbral actual", marker=dict(color=ROJO, size=12)))
            fig.update_layout(title="Curva de captación",
                              xaxis_title="% de clientes llamados (ordenados por puntaje)",
                              yaxis_title="% de suscriptores captados", height=380, margin=dict(t=60, b=40),
                              legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig, width="stretch")
            st.caption("Cuanto más arriba de la diagonal, mejor ordena el modelo. El punto rojo muestra el umbral elegido.")
        else:
            st.info("No hay suficientes suscriptores en este segmento para dibujar la curva de captación.")

    # métricas según umbral (curva precisión-recall)
    if y_s.sum() > 0 and len(np.unique(y_s)) > 1:
        prec, rec, umb = precision_recall_curve(y_s, p_s)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=umb, y=rec[:-1], name="Recall", line=dict(color=AZUL)))
        fig.add_trace(go.Scatter(x=umb, y=prec[:-1], name="Precisión", line=dict(color="#e67e22")))
        fig.add_hline(y=RECALL_META, line=dict(color=AZUL, dash="dot"), annotation_text="Meta recall 0,60")
        fig.add_hline(y=PRECISION_META, line=dict(color="#e67e22", dash="dot"), annotation_text="Meta precisión 0,25",
                      annotation_position="bottom right")
        fig.add_vline(x=umbral, line=dict(color=ROJO), annotation_text="Umbral actual")
        fig.update_layout(title="Recall y precisión según el umbral", xaxis_title="Umbral (puntaje mínimo para llamar)",
                          yaxis_title="Valor de la métrica (0 a 1)", height=360, margin=dict(t=60, b=40),
                          legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig, width="stretch")
        st.caption("Subir el umbral mejora la precisión (menos llamadas perdidas) pero reduce el recall (más clientes interesados quedan fuera).")

# ---------------------------------------------------------------- 3. Evaluar un cliente
with tab_cli:
    st.subheader("Evaluar a un cliente nuevo")
    st.markdown("Ingrese los datos del cliente. El modelo devuelve su puntaje y si conviene incluirlo en la lista de "
                f"llamadas con el umbral actual ({num(umbral)}).")
    op = R["opciones"]
    with st.form("cliente"):
        a, b, c = st.columns(3)
        edad = a.text_input("Edad (años)", placeholder="Ej.: 35")
        trabajo = a.selectbox("Tipo de trabajo", op["job"], index=None, placeholder="Seleccione…",
                              format_func=lambda v: TRABAJOS.get(v, v))
        civil = a.selectbox("Estado civil", op["marital"], index=None, placeholder="Seleccione…",
                            format_func=lambda v: ESTADO_CIVIL.get(v, v))
        educ = a.selectbox("Nivel educacional", op["education"], index=None, placeholder="Seleccione…",
                           format_func=lambda v: EDUCACION.get(v, v))
        saldo = b.text_input("Saldo promedio anual (euros)", placeholder="Ej.: 1500 (puede ser negativo)")
        mora = b.selectbox("¿Tiene crédito en mora?", ["no", "yes"], index=None, placeholder="Seleccione…",
                           format_func=lambda v: "Sí" if v == "yes" else "No")
        hipo = b.selectbox("¿Tiene crédito hipotecario?", ["no", "yes"], index=None, placeholder="Seleccione…",
                           format_func=lambda v: "Sí" if v == "yes" else "No")
        consumo = b.selectbox("¿Tiene crédito de consumo?", ["no", "yes"], index=None, placeholder="Seleccione…",
                              format_func=lambda v: "Sí" if v == "yes" else "No")
        previa = c.selectbox("Resultado de la campaña anterior", list(POUTCOME), index=None, placeholder="Seleccione…",
                             format_func=lambda v: POUTCOME[v])
        dias = c.text_input("Días desde el contacto en la campaña anterior", placeholder="Solo si hubo campaña previa. Ej.: 180")
        previos = c.text_input("N.º de contactos antes de esta campaña", placeholder="Solo si hubo campaña previa. Ej.: 2")
        enviar = st.form_submit_button("Evaluar cliente", type="primary")

    if enviar:
        errores = []

        def entero(texto, nombre, minimo, maximo):
            t = (texto or "").strip().replace(".", "").replace(" ", "")
            if not t:
                errores.append(f"Falta **{nombre}**.")
                return None
            try:
                v = int(t)
            except ValueError:
                errores.append(f"**{nombre}** debe ser un número entero (se ingresó «{texto}»).")
                return None
            if not minimo <= v <= maximo:
                errores.append(f"**{nombre}** debe estar entre {miles(minimo)} y {miles(maximo)} (se ingresó {miles(v)}).")
                return None
            return v

        v_edad = entero(edad, "Edad", 18, 100)
        v_saldo = entero(saldo, "Saldo promedio anual", -20000, 200000)
        for valor, nombre in [(trabajo, "Tipo de trabajo"), (civil, "Estado civil"), (educ, "Nivel educacional"),
                              (mora, "Crédito en mora"), (hipo, "Crédito hipotecario"), (consumo, "Crédito de consumo"),
                              (previa, "Resultado de la campaña anterior")]:
            if valor is None:
                errores.append(f"Seleccione una opción en **{nombre}**.")
        if previa is None or previa == "unknown":
            v_dias, v_prev = -1, 0
            if previa == "unknown" and ((dias or "").strip() or (previos or "").strip()):
                st.info("Como el cliente no tuvo campaña previa, se ignoran los días y contactos previos ingresados.")
        else:
            v_dias = entero(dias, "Días desde el contacto en la campaña anterior", 1, 999)
            v_prev = entero(previos, "N.º de contactos antes de esta campaña", 1, 300)

        if errores:
            st.error("No se pudo evaluar al cliente. Corrija lo siguiente:\n\n" + "\n".join(f"- {e}" for e in errores))
        else:
            try:
                crudo = pd.DataFrame([{"age": v_edad, "job": trabajo, "marital": civil, "education": educ,
                                       "default": mora, "balance": v_saldo, "housing": hipo, "loan": consumo,
                                       "pdays": v_dias, "previous": v_prev, "poutcome": previa}])
                x = transformar_registro(crudo, R["columnas"])
                puntaje = float(R["modelo"].predict_proba(x)[0, 1])
                percentil = float((R["proba_te"] < puntaje).mean())
                r1, r2, r3 = st.columns(3)
                r1.metric("Puntaje del cliente", num(puntaje, 3))
                r2.metric("Recomendación", "Llamar" if puntaje >= umbral else "No priorizar")
                r3.metric("Supera al", pct(percentil, 0) + " de los clientes")
                if puntaje >= umbral:
                    st.success(f"El puntaje ({num(puntaje, 3)}) supera el umbral ({num(umbral)}): se recomienda incluirlo "
                               "en la lista de llamadas.")
                else:
                    st.warning(f"El puntaje ({num(puntaje, 3)}) está bajo el umbral ({num(umbral)}): no se prioriza; "
                               "podría contactarse por un canal más barato (correo o mensaje).")
                st.caption("El puntaje sirve para ordenar clientes: no es una probabilidad calibrada de suscripción, "
                           "porque el modelo se entrenó con pesos balanceados.")
            except Exception as e:
                st.error(f"Ocurrió un problema al evaluar el registro. Revise los datos ingresados. Detalle: {e}")

# ---------------------------------------------------------------- 4. Modelo y limitaciones
with tab_mod:
    a, b = st.columns([1, 1])
    with a:
        st.subheader("Cómo se construyó")
        st.markdown(
            "- **Técnica:** clasificación binaria supervisada (¿suscribe un depósito a plazo?).\n"
            "- **Modelo elegido:** random forest de 300 árboles, profundidad máxima 8, mínimo 10 clientes por hoja y "
            "pesos de clase balanceados (semilla 7).\n"
            f"- **Umbral:** {num(UMBRAL_MODELO)}, el de mayor precisión que logra recall ≥ 0,60 en validación cruzada "
            "de 5 folds sobre entrenamiento.\n"
            "- **Variables (33):** edad, trabajo, estado civil, educación, saldo, créditos, historial de campañas "
            "anteriores y 3 variables creadas: edad_extrema, log_balance y sin_creditos.\n"
            "- **Excluidas:** duration (solo se conoce después de la llamada), contact (28,8 % desconocido) y campaign, "
            "day y month (no se conocen al armar la lista antes de la campaña).")
        st.markdown("**Comparación en el conjunto de prueba** (Cuaderno 1, celda 23):")
        st.dataframe(pd.DataFrame({
            "Modelo": ["Clase mayoritaria", "Árbol prof. 3 (línea base)", "Regresión logística", "Random forest (elegido)"],
            "AP": ["0,1169", "0,2933", "0,3707", "0,3915"],
            "Recall": ["0,0000", "0,6596", "0,6036", "0,6202"],
            "Precisión": ["0,0000", "0,1970", "0,2365", "0,2463"],
            "F1": ["0,0000", "0,3034", "0,3398", "0,3526"],
        }), hide_index=True, width="stretch")
    with b:
        st.subheader("Variables más importantes")
        top = st.slider("Cantidad de variables a mostrar", 5, 20, 10)
        imp = R["importancias"].head(top)[::-1]
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=AZUL))
        fig.update_layout(title=f"Top {top} variables (importancia por reducción de impureza)",
                          xaxis_title="Importancia relativa (suma 1)", yaxis_title="Variable",
                          height=120 + 28 * top, margin=dict(t=60, b=40))
        st.plotly_chart(fig, width="stretch")
        st.caption("poutcome_success = éxito en la campaña anterior; pdays = días desde el contacto previo; "
                   "housing = crédito hipotecario. La importancia indica qué usa el modelo, no la dirección ni la causa del efecto.")
    st.subheader("Limitaciones")
    st.markdown(
        "1. **Antigüedad:** los datos son de 2008–2010 y de un solo banco; hay que validarlo con campañas recientes.\n"
        "2. **Información limitada:** el 81,7 % de los clientes no tuvo campaña previa y faltan variables como ingresos.\n"
        "3. **Precisión bajo la meta (0,2463 < 0,25):** unas 3 de cada 4 llamadas recomendadas no terminan en venta; la "
        "rentabilidad depende de costos que el dataset no incluye.\n"
        "4. **Puntaje, no probabilidad:** sirve para ordenar clientes, no para estimar la probabilidad exacta.\n"
        "5. **Predicción, no causalidad:** el modelo no prueba que llamar antes cause más ventas; se recomienda un piloto "
        "con grupo de control.")

st.divider()
st.caption("Grupo 7: Marcelo Arenas, Cristian Galleguillos, Matias Jaramillo, Juan Osorio y Álvaro Vergara · "
           "Universidad San Sebastián · 2026")
