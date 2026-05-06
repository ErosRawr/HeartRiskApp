"""
Heart Disease Risk Prediction System
=====================================
A clinical decision-support tool built with Streamlit and scikit-learn.
Supports English / Spanish (EN / ES) UI language switching.
"""

import os
import sqlite3
from datetime import datetime
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# PAGE CONFIG  (must be the first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Risk Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# DATASET PATH  — deployment-safe
#
# Priority order:
#   1. HEART_DATASET environment variable  (set this on Streamlit Cloud)
#   2. heart_failure_clinical_records_dataset.csv  next to this script
#
# On Streamlit Cloud: add a Secret or env-var called HEART_DATASET, or simply
# commit the CSV to your repo in the same folder as Heart.py.
# ─────────────────────────────────────────────
DATASET_PATH: str = os.environ.get(
    "HEART_DATASET",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "heart_failure_clinical_records_dataset.csv"),
)

# ─────────────────────────────────────────────
# TRANSLATIONS
# ─────────────────────────────────────────────
TRANSLATIONS: dict = {
    "EN": {
        "lang_label":       "Language / Idioma",
        "page_title":       "Heart Disease Risk Prediction",
        "page_caption":     "Enter the patient's clinical parameters below. The model will estimate cardiovascular mortality risk and provide actionable guidance.",
        "dataset_error":    "**Dataset not found.**\n\nExpected path: `{path}`\n\nPlace `heart_failure_clinical_records_dataset.csv` in the same directory as this script, or set the `HEART_DATASET` environment variable.",
        "footer":           "This tool is for clinical decision support only and does not replace professional medical advice.",
        "sidebar_title":    "Heart Risk Predictor",
        "model_status":     "Model Status",
        "model_ready":      "Ready — {acc:.1f}% accuracy",
        "model_error":      "Model not loaded",
        "about_text":       "This tool uses a Random Forest classifier trained on the Heart Failure Clinical Records dataset to estimate cardiovascular risk.",
        "recent_preds":     "Recent Predictions",
        "no_history":       "No predictions recorded yet.",
        "form_header":      "Patient Clinical Data",
        "submit_btn":       "Analyse Risk",
        "yes":              "Yes",
        "no":               "No",
        "male":             "Male",
        "female":           "Female",
        "risk_level":       "Predicted Risk Level",
        "risk_prob":        "Risk Probability",
        "chart_header":     "Key Metrics vs. Dataset Average",
        "your_values":      "Your Values",
        "dataset_avg":      "Dataset Avg",
        "recs_header":      "Clinical Recommendations",
        "feat_importance":  "Model Feature Importance",
        "download_pdf":     "Download PDF Report",
        "low_risk":         "Low Risk",
        "moderate_risk":    "Moderate Risk",
        "high_risk":        "High Risk",
        "rec_low": [
            "Maintain a balanced, heart-healthy diet.",
            "Engage in at least 150 minutes of moderate exercise per week.",
            "Schedule an annual cardiovascular check-up.",
            "Avoid smoking and limit alcohol consumption.",
        ],
        "rec_moderate": [
            "Reduce dietary sodium to below 2,300 mg/day.",
            "Monitor blood pressure at home daily.",
            "Consult a registered dietitian or nutritionist.",
            "Discuss lipid-lowering therapy with your physician.",
        ],
        "rec_high": [
            "URGENT: Seek cardiology consultation as soon as possible.",
            "Strictly adhere to all prescribed medications.",
            "Cease smoking immediately — consider cessation programmes.",
            "Limit physical exertion until reviewed by a specialist.",
        ],
        "pdf_title":        "Heart Disease Risk Assessment Report",
        "pdf_generated":    "Generated on",
        "pdf_risk_section": "Predicted Risk Level",
        "pdf_probability":  "probability",
        "pdf_data_section": "Patient Clinical Data",
        "pdf_param":        "Parameter",
        "pdf_patient_val":  "Patient Value",
        "pdf_avg_val":      "Dataset Average",
        "pdf_rec_section":  "Clinical Recommendations",
        "pdf_disclaimer":   "This report is generated by an AI-assisted clinical decision-support tool and does not constitute a medical diagnosis. Always consult a qualified healthcare professional.",
        "hist_date":        "Date",
        "hist_age":         "Age",
        "hist_risk":        "Risk",
        "hist_prob":        "Probability (%)",
    },
    "ES": {
        "lang_label":       "Language / Idioma",
        "page_title":       "Prediccion de Riesgo Cardiaco",
        "page_caption":     "Ingrese los parametros clinicos del paciente. El modelo estimara el riesgo de mortalidad cardiovascular y proporcionara orientacion.",
        "dataset_error":    "**Archivo no encontrado.**\n\nRuta esperada: `{path}`\n\nColoque `heart_failure_clinical_records_dataset.csv` en el mismo directorio que este script, o configure la variable de entorno `HEART_DATASET`.",
        "footer":           "Esta herramienta es solo de apoyo clinico y no reemplaza el consejo medico profesional.",
        "sidebar_title":    "Predictor de Riesgo Cardiaco",
        "model_status":     "Estado del Modelo",
        "model_ready":      "Listo — {acc:.1f}% de precision",
        "model_error":      "Modelo no cargado",
        "about_text":       "Esta herramienta usa un clasificador de Bosque Aleatorio entrenado en registros clinicos de insuficiencia cardiaca para estimar el riesgo cardiovascular.",
        "recent_preds":     "Predicciones Recientes",
        "no_history":       "No hay predicciones registradas aun.",
        "form_header":      "Datos Clinicos del Paciente",
        "submit_btn":       "Analizar Riesgo",
        "yes":              "Si",
        "no":               "No",
        "male":             "Masculino",
        "female":           "Femenino",
        "risk_level":       "Nivel de Riesgo Predicho",
        "risk_prob":        "Probabilidad de Riesgo",
        "chart_header":     "Metricas Clave vs. Promedio del Dataset",
        "your_values":      "Sus Valores",
        "dataset_avg":      "Promedio Dataset",
        "recs_header":      "Recomendaciones Clinicas",
        "feat_importance":  "Importancia de Caracteristicas del Modelo",
        "download_pdf":     "Descargar Reporte PDF",
        "low_risk":         "Riesgo Bajo",
        "moderate_risk":    "Riesgo Moderado",
        "high_risk":        "Riesgo Alto",
        "rec_low": [
            "Mantener una dieta equilibrada y cardiosaludable.",
            "Realizar al menos 150 minutos de ejercicio moderado por semana.",
            "Programar un chequeo cardiovascular anual.",
            "Evitar fumar y limitar el consumo de alcohol.",
        ],
        "rec_moderate": [
            "Reducir el sodio en la dieta a menos de 2,300 mg/dia.",
            "Monitorear la presion arterial en casa diariamente.",
            "Consultar con un dietista o nutricionista registrado.",
            "Hablar con su medico sobre terapia para reducir lipidos.",
        ],
        "rec_high": [
            "URGENTE: Buscar consulta cardiologica lo antes posible.",
            "Seguir estrictamente todos los medicamentos recetados.",
            "Dejar de fumar de inmediato — considere programas de cesacion.",
            "Limitar el esfuerzo fisico hasta ser evaluado por un especialista.",
        ],
        "pdf_title":        "Reporte de Evaluacion de Riesgo Cardiaco",
        "pdf_generated":    "Generado el",
        "pdf_risk_section": "Nivel de Riesgo Predicho",
        "pdf_probability":  "probabilidad",
        "pdf_data_section": "Datos Clinicos del Paciente",
        "pdf_param":        "Parametro",
        "pdf_patient_val":  "Valor del Paciente",
        "pdf_avg_val":      "Promedio del Dataset",
        "pdf_rec_section":  "Recomendaciones Clinicas",
        "pdf_disclaimer":   "Este reporte es generado por una herramienta de apoyo clinico basada en IA y no constituye un diagnostico medico. Siempre consulte a un profesional de la salud calificado.",
        "hist_date":        "Fecha",
        "hist_age":         "Edad",
        "hist_risk":        "Riesgo",
        "hist_prob":        "Probabilidad (%)",
    },
}

# ─────────────────────────────────────────────
# FIELD METADATA
# step  = increment for the +/- buttons
# min / max = sensible clinical bounds
# ─────────────────────────────────────────────
FIELD_META: dict = {
    "age": {
        "type": "numeric", "min": 1.0, "max": 120.0, "step": 1.0,
        "label_en": "Age (years)",                   "help_en": "Patient age in years",
        "label_es": "Edad (años)",                   "help_es": "Edad del paciente en años",
    },
    "anaemia": {
        "type": "binary",
        "label_en": "Anaemia",                       "help_en": "Reduction of haemoglobin or red blood cells",
        "label_es": "Anemia",                        "help_es": "Reduccion de hemoglobina o globulos rojos",
    },
    "creatinine_phosphokinase": {
        "type": "numeric", "min": 1.0, "max": 8000.0, "step": 10.0,
        "label_en": "CPK Level (mcg/L)",             "help_en": "Level of creatinine phosphokinase in blood",
        "label_es": "Nivel CPK (mcg/L)",             "help_es": "Nivel de creatinina fosfocinasa en sangre",
    },
    "diabetes": {
        "type": "binary",
        "label_en": "Diabetes",                      "help_en": "Patient has diabetes",
        "label_es": "Diabetes",                      "help_es": "El paciente tiene diabetes",
    },
    "ejection_fraction": {
        "type": "numeric", "min": 1.0, "max": 100.0, "step": 1.0,
        "label_en": "Ejection Fraction (%)",         "help_en": "Percentage of blood leaving the heart each contraction",
        "label_es": "Fraccion de Eyeccion (%)",      "help_es": "Porcentaje de sangre que sale del corazon por contraccion",
    },
    "high_blood_pressure": {
        "type": "binary",
        "label_en": "High Blood Pressure",           "help_en": "Patient has hypertension",
        "label_es": "Presion Arterial Alta",         "help_es": "El paciente tiene hipertension",
    },
    "platelets": {
        "type": "numeric", "min": 25000.0, "max": 850000.0, "step": 5000.0,
        "label_en": "Platelets (kiloplatelets/mL)",  "help_en": "Platelet count in blood",
        "label_es": "Plaquetas (kiloplaquetas/mL)",  "help_es": "Conteo de plaquetas en sangre",
    },
    "serum_creatinine": {
        "type": "numeric", "min": 0.1, "max": 20.0, "step": 0.1,
        "label_en": "Serum Creatinine (mg/dL)",      "help_en": "Creatinine level in blood serum",
        "label_es": "Creatinina Serica (mg/dL)",     "help_es": "Nivel de creatinina en suero sanguineo",
    },
    "serum_sodium": {
        "type": "numeric", "min": 100.0, "max": 150.0, "step": 1.0,
        "label_en": "Serum Sodium (mEq/L)",          "help_en": "Sodium level in blood serum",
        "label_es": "Sodio Serico (mEq/L)",          "help_es": "Nivel de sodio en suero sanguineo",
    },
    "sex": {
        "type": "sex",
        "label_en": "Sex",                           "help_en": "Patient biological sex",
        "label_es": "Sexo",                          "help_es": "Sexo biologico del paciente",
    },
    "smoking": {
        "type": "binary",
        "label_en": "Smoking",                       "help_en": "Patient smokes",
        "label_es": "Tabaquismo",                    "help_es": "El paciente fuma",
    },
    "time": {
        "type": "numeric", "min": 1.0, "max": 300.0, "step": 1.0,
        "label_en": "Follow-up Period (days)",       "help_en": "Duration of follow-up in days",
        "label_es": "Periodo de Seguimiento (dias)", "help_es": "Duracion del seguimiento en dias",
    },
}

# Platelets excluded — its scale (~250 000) dwarfs the other metrics and hides the bars
COMPARISON_METRICS = ["age", "ejection_fraction", "serum_sodium"]

# ─────────────────────────────────────────────
# GLOBAL STYLING
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&display=swap');
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

        [data-testid="stSidebar"] { background: #0f1117; }
        [data-testid="stSidebar"] * { color: #e8eaf0 !important; }

        .risk-badge {
            display: inline-block;
            padding: 0.35em 1.1em;
            border-radius: 999px;
            font-weight: 600;
            font-size: 1rem;
            letter-spacing: 0.03em;
        }
        .risk-low    { background:#1a3d2b; color:#4ade80; border:1px solid #4ade80; }
        .risk-medium { background:#3d2e0a; color:#fbbf24; border:1px solid #fbbf24; }
        .risk-high   { background:#3d0f0f; color:#f87171; border:1px solid #f87171; }

        .section-header {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #6b7280;
            margin-bottom: 0.6rem;
        }

        .stProgress > div > div > div > div { background: #3b82f6; }

        div[data-testid="stFormSubmitButton"] > button {
            background: #2563eb; color: #fff; border: none;
            border-radius: 8px; font-weight: 600;
            padding: 0.6rem 2rem; font-size: 0.95rem;
            transition: background 0.2s;
        }
        div[data-testid="stFormSubmitButton"] > button:hover { background: #1d4ed8; }

        #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# LANGUAGE HELPERS
# ─────────────────────────────────────────────
def t(key: str) -> str:
    """Return translated string for the active UI language."""
    lang = st.session_state.get("lang", "EN")
    return TRANSLATIONS[lang].get(key, key)


def field_label(field: str) -> str:
    lang = st.session_state.get("lang", "EN").lower()
    return FIELD_META[field].get(f"label_{lang}", field)


def field_help(field: str) -> str:
    lang = st.session_state.get("lang", "EN").lower()
    return FIELD_META[field].get(f"help_{lang}", "")

# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
@st.cache_resource
def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect("patients_history.db", check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            date        TEXT    NOT NULL,
            age         INTEGER,
            risk        TEXT    NOT NULL,
            probability REAL    NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def save_record(conn: sqlite3.Connection, age: int, risk: str, probability: float) -> None:
    conn.execute(
        "INSERT INTO history (date, age, risk, probability) VALUES (?, ?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), age, risk, round(probability, 4)),
    )
    conn.commit()


def load_history(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT date, age, risk, ROUND(probability*100,2) AS prob "
        "FROM history ORDER BY id DESC LIMIT 50",
        conn,
    )
    if df.empty:
        return df
    df.columns = [t("hist_date"), t("hist_age"), t("hist_risk"), t("hist_prob")]
    return df

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=True)
def train_model():
    """Load CSV, train Random Forest, return (model, accuracy, feature_names, avg_values)."""
    if not os.path.exists(DATASET_PATH):
        return None, 0.0, None, None

    df = pd.read_csv(DATASET_PATH)
    X  = df.drop("DEATH_EVENT", axis=1)
    y  = df["DEATH_EVENT"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, clf.predict(X_test))
    return clf, accuracy, X.columns.tolist(), X.mean()

# ─────────────────────────────────────────────
# RISK CLASSIFICATION
# ─────────────────────────────────────────────
def classify_risk(probability_pct: float) -> tuple:
    """Return (translated_label, css_class)."""
    if probability_pct <= 33:
        return t("low_risk"), "risk-low"
    if probability_pct <= 66:
        return t("moderate_risk"), "risk-medium"
    return t("high_risk"), "risk-high"

# ─────────────────────────────────────────────
# PDF REPORT
# ─────────────────────────────────────────────
def generate_pdf_report(risk: str, probability_pct: float, user_input: dict, avg_values: pd.Series) -> BytesIO:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        leftMargin=0.85*inch, rightMargin=0.85*inch,
        topMargin=0.9*inch,   bottomMargin=0.9*inch,
    )

    styles    = getSampleStyleSheet()
    brand_blue = colors.HexColor("#2563eb")
    dark       = colors.HexColor("#111827")
    muted      = colors.HexColor("#6b7280")

    title_style = ParagraphStyle(
        "Title", parent=styles["Title"],
        fontSize=22, textColor=brand_blue, spaceAfter=4, fontName="Helvetica-Bold",
    )
    sub_style = ParagraphStyle(
        "Sub", parent=styles["Normal"], fontSize=10, textColor=muted, spaceAfter=18,
    )
    heading_style = ParagraphStyle(
        "Heading", parent=styles["Heading2"],
        fontSize=11, textColor=dark, spaceBefore=14, spaceAfter=6, fontName="Helvetica-Bold",
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=10, textColor=dark, leading=15,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer", parent=body_style, fontSize=8, textColor=muted,
    )

    story = [
        Paragraph(t("pdf_title"), title_style),
        Paragraph(f"{t('pdf_generated')} {datetime.now().strftime('%d %B %Y, %H:%M')}", sub_style),
        HRFlowable(width="100%", thickness=1, color=brand_blue, spaceAfter=14),
    ]

    # Risk summary
    story.append(Paragraph(t("pdf_risk_section"), heading_style))
    risk_color = {
        t("low_risk"):      colors.HexColor("#4ade80"),
        t("moderate_risk"): colors.HexColor("#fbbf24"),
        t("high_risk"):     colors.HexColor("#f87171"),
    }.get(risk, dark)

    risk_table = Table(
        [[Paragraph(f"<b>{risk}</b>", body_style),
          Paragraph(f"<b>{probability_pct:.1f}%</b> {t('pdf_probability')}", body_style)]],
        colWidths=[2.5*inch, 4*inch],
    )
    risk_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,0), risk_color),
        ("BACKGROUND", (1,0), (1,0), colors.HexColor("#f9fafb")),
        ("TEXTCOLOR",  (0,0), (0,0), colors.white),
        ("FONTNAME",   (0,0), (-1,-1), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,-1), 12),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
        ("ROWPADDING", (0,0), (-1,-1), 10),
    ]))
    story += [risk_table, Spacer(1, 0.2*inch)]

    # Clinical data table
    story.append(Paragraph(t("pdf_data_section"), heading_style))
    rows = [[t("pdf_param"), t("pdf_patient_val"), t("pdf_avg_val")]]
    for field, val in user_input.items():
        label   = field_label(field)
        avg_val = avg_values[field]
        ftype   = FIELD_META.get(field, {}).get("type", "numeric")
        if ftype == "sex":
            display     = t("male") if val == 1 else t("female")
            avg_display = f"{avg_val:.0%}"
        elif ftype == "binary":
            display     = t("yes") if val == 1 else t("no")
            avg_display = f"{avg_val:.0%}"
        else:
            display     = f"{val:,.2f}"
            avg_display = f"{avg_val:,.2f}"
        rows.append([label, display, avg_display])

    data_table = Table(rows, colWidths=[2.8*inch, 1.9*inch, 1.9*inch])
    data_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  brand_blue),
        ("TEXTCOLOR",     (0,0), (-1,0),  colors.white),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ROWPADDING",    (0,0), (-1,-1), 6),
        ("GRID",          (0,0), (-1,-1), 0.5, colors.HexColor("#e5e7eb")),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, colors.HexColor("#f3f4f6")]),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
    ]))
    story += [data_table, Spacer(1, 0.2*inch)]

    # Recommendations
    story.append(Paragraph(t("pdf_rec_section"), heading_style))
    recs = t("rec_low") if probability_pct <= 33 else (t("rec_moderate") if probability_pct <= 66 else t("rec_high"))
    for rec in recs:
        story.append(Paragraph(f"- {rec}", body_style))
    story.append(Spacer(1, 0.15*inch))

    story.append(HRFlowable(width="100%", thickness=0.5, color=muted, spaceBefore=12))
    story.append(Paragraph(f"<i>{t('pdf_disclaimer')}</i>", disclaimer_style))

    doc.build(story)
    buffer.seek(0)
    return buffer

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
def render_sidebar(model, accuracy: float, conn: sqlite3.Connection) -> None:
    with st.sidebar:
        # Language toggle — always at the top
        current_lang = st.session_state.get("lang", "EN")
        lang_choice  = st.radio(
            t("lang_label"),
            options=["EN", "ES"],
            horizontal=True,
            index=0 if current_lang == "EN" else 1,
        )
        if lang_choice != current_lang:
            st.session_state["lang"] = lang_choice
            st.rerun()

        st.markdown("---")
        st.markdown(f"## {t('sidebar_title')}")
        st.markdown("---")

        st.markdown(f"**{t('model_status')}**")
        if model is not None:
            st.success(t("model_ready").format(acc=accuracy * 100))
        else:
            st.error(t("model_error"))

        st.markdown("---")
        st.caption(t("about_text"))

        st.markdown("---")
        st.markdown(f"**{t('recent_preds')}**")
        history = load_history(conn)
        if history.empty:
            st.caption(t("no_history"))
        else:
            st.dataframe(history.head(8), use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────
def render_input_form(feature_names: list, avg_values: pd.Series):
    st.markdown(f'<p class="section-header">{t("form_header")}</p>', unsafe_allow_html=True)

    with st.form("risk_form", clear_on_submit=False):
        cols = st.columns(3)
        user_input: dict = {}

        for i, field in enumerate(feature_names):
            meta  = FIELD_META.get(field, {})
            ftype = meta.get("type", "numeric")

            with cols[i % 3]:
                if ftype == "binary":
                    user_input[field] = st.selectbox(
                        field_label(field),
                        options=[0, 1],
                        format_func=lambda x: t("yes") if x == 1 else t("no"),
                        help=field_help(field),
                    )
                elif ftype == "sex":
                    user_input[field] = st.selectbox(
                        field_label(field),
                        options=[0, 1],
                        format_func=lambda x: t("male") if x == 1 else t("female"),
                        help=field_help(field),
                    )
                else:
                    step = float(meta.get("step", 1.0))
                    if step >= 1.0:
                        user_input[field] = st.number_input(
                            field_label(field),
                            min_value=int(meta.get("min", 0)),
                            max_value=int(meta.get("max", 999999)),
                            value=int(round(avg_values[field])),
                            step=int(step),
                            format="%d",
                            help=field_help(field),
                        )
                    else:
                        user_input[field] = st.number_input(
                            field_label(field),
                            min_value=float(meta.get("min", 0.0)),
                            max_value=float(meta.get("max", 1e9)),
                            value=float(round(avg_values[field], 2)),
                            step=step,
                            format="%.2f",
                            help=field_help(field),
                        )

        submitted = st.form_submit_button(t("submit_btn"), use_container_width=True)

    return user_input if submitted else None

# ─────────────────────────────────────────────
# RESULTS PANEL
# ─────────────────────────────────────────────
def render_results(user_input: dict, model, feature_names: list, avg_values: pd.Series, conn: sqlite3.Connection) -> None:
    input_df = pd.DataFrame([user_input])[feature_names]
    prob_pct = model.predict_proba(input_df)[0][1] * 100
    risk, css_class = classify_risk(prob_pct)

    save_record(conn, int(user_input.get("age", 0)), risk, prob_pct / 100)

    st.markdown("<hr style='border:none;border-top:1px solid #2a2d3a;margin:1.5rem 0'>", unsafe_allow_html=True)

    # Risk summary row
    col_risk, col_prob = st.columns([3, 2])
    with col_risk:
        st.markdown(f'<p class="section-header">{t("risk_level")}</p>', unsafe_allow_html=True)
        st.markdown(f'<span class="risk-badge {css_class}">{risk}</span>', unsafe_allow_html=True)
    with col_prob:
        st.markdown(f'<p class="section-header">{t("risk_prob")}</p>', unsafe_allow_html=True)
        st.metric(label="", value=f"{prob_pct:.1f}%")

    st.progress(int(prob_pct))
    st.markdown("<br>", unsafe_allow_html=True)

    # Chart + Recommendations
    col_chart, col_recs = st.columns([3, 2])

    with col_chart:
        st.markdown(f'<p class="section-header">{t("chart_header")}</p>', unsafe_allow_html=True)
        comp_df = pd.DataFrame(
            {
                t("your_values"): [user_input[m] for m in COMPARISON_METRICS],
                t("dataset_avg"): [float(avg_values[m]) for m in COMPARISON_METRICS],
            },
            index=[field_label(m) for m in COMPARISON_METRICS],
        )
        fig, ax = plt.subplots(figsize=(6, 3.4))
        fig.patch.set_facecolor("#0f1117")
        ax.set_facecolor("#1a1d27")
        comp_df.plot(kind="bar", ax=ax, color=["#3b82f6", "#374151"], edgecolor="none", width=0.6)
        ax.tick_params(colors="#9ca3af", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#2a2d3a")
        ax.legend(facecolor="#1a1d27", labelcolor="#e5e7eb", fontsize=8)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_recs:
        st.markdown(f'<p class="section-header">{t("recs_header")}</p>', unsafe_allow_html=True)
        recs = t("rec_low") if prob_pct <= 33 else (t("rec_moderate") if prob_pct <= 66 else t("rec_high"))
        rec_text = "\n\n".join(f"- {r}" for r in recs)
        if prob_pct <= 33:
            st.success(rec_text)
        elif prob_pct <= 66:
            st.warning(rec_text)
        else:
            st.error(rec_text)

    # Feature importance (collapsible)
    with st.expander(t("feat_importance"), expanded=False):
        importance_df = (
            pd.Series(model.feature_importances_, index=feature_names)
            .rename(index=lambda f: field_label(f))
            .sort_values(ascending=True)
        )
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_facecolor("#0f1117")
        ax2.set_facecolor("#1a1d27")
        importance_df.plot(kind="barh", ax=ax2, color="#3b82f6", edgecolor="none")
        ax2.tick_params(colors="#9ca3af", labelsize=8)
        for spine in ax2.spines.values():
            spine.set_color("#2a2d3a")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    # PDF download
    st.markdown("<br>", unsafe_allow_html=True)
    pdf_buf = generate_pdf_report(risk, prob_pct, user_input, avg_values)
    st.download_button(
        label=t("download_pdf"),
        data=pdf_buf,
        file_name=f"HeartRisk_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main() -> None:
    if "lang" not in st.session_state:
        st.session_state["lang"] = "EN"

    conn = get_db_connection()
    model, accuracy, feature_names, avg_values = train_model()

    render_sidebar(model, accuracy, conn)

    st.title(t("page_title"))
    st.caption(t("page_caption"))
    st.markdown("<br>", unsafe_allow_html=True)

    if model is None:
        st.error(t("dataset_error").format(path=DATASET_PATH))
        st.stop()

    user_input = render_input_form(feature_names, avg_values)
    if user_input is not None:
        render_results(user_input, model, feature_names, avg_values, conn)

    st.markdown(
        f"<br><hr style='border:none;border-top:1px solid #2a2d3a'>"
        f"<p style='text-align:center;color:#4b5563;font-size:0.78rem;'>{t('footer')}</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()