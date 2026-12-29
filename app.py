from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import sklearn
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from features import add_features
from train import main

ROOT = Path(__file__).resolve().parent
BAD, OK = "#a92f57", "#17755c"
st.set_page_config(page_title="Analyse des tumeurs du sein", page_icon="🔬", layout="wide")
st.markdown("""<style>
.block-container{max-width:1200px;padding-top:3.5rem}
.head{border-bottom:3px solid #175a86;padding-bottom:14px;margin-bottom:22px}
.head h1{font-size:1.9rem;padding:0;margin:0}.head p{color:#566877;margin:4px 0 0}
[data-testid="stMetric"]{background:#fff;border:1px solid #d9e1e8;border-radius:12px;padding:16px}
[data-testid="stSidebar"]{border-right:1px solid #d9e1e8}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Préparation des modèles (premier lancement)...")
def load_models():
    path = ROOT / "models" / "artifacts.joblib"
    try:
        art = joblib.load(path)
        if art.get("sklearn_version") == sklearn.__version__:
            return art
    except Exception:
        pass  # fichier absent, abîmé ou créé par un ancien code : on réentraîne
    main(force=True)
    return joblib.load(path)


@st.cache_data
def load_test_set():
    data = load_breast_cancer(as_frame=True)
    y = 1 - data.target  # 1 = maligne
    _, X_test, _, y_test = train_test_split(data.data, y, test_size=0.2, stratify=y, random_state=42)
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


art = load_models()
X_test, y_test = load_test_set()
names, means = art["feature_names"], art["mean_cols"]

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Module", ["Vue d'ensemble", "Classification", "Segmentation K-means", "Régression", "Explicabilité (XAI)"], label_visibility="collapsed")
    st.divider()
    case = st.selectbox("Cas de test", range(len(X_test)),
                        format_func=lambda i: f"Cas {i+1} · réel : {'maligne' if y_test[i] else 'bénigne'}")
    st.caption("Prototype pédagogique, pas un outil de diagnostic médical.")

st.markdown('<div class="head"><h1>Analyse des tumeurs du sein</h1><p>Classification, segmentation, régression et explicabilité</p></div>', unsafe_allow_html=True)


def inputs(columns, n_cols):
    """Champs préremplis avec le cas choisi, rechargés quand le cas change."""
    changed = st.session_state.get("loaded") != case
    cols = st.columns(n_cols)
    values = {}
    for i, name in enumerate(columns):
        key = f"f_{name}"
        if changed or key not in st.session_state:
            st.session_state[key] = float(X_test.at[case, name])
        values[name] = cols[i % n_cols].number_input(name, min_value=0.0, step=None, format="%.5f", key=key)
    st.session_state["loaded"] = case
    return pd.DataFrame([values])


def bars(series, title, x_title):
    fig = px.bar(x=series.values, y=series.index, orientation="h", title=title, labels={"x": x_title, "y": ""})
    fig.update_traces(marker_color=[BAD if v > 0 else OK for v in series.values])
    st.plotly_chart(fig, width="stretch")


@st.cache_data
def shapley(row, n=80):
    rng = np.random.default_rng(42)
    x = add_features(row)
    base = art["train_reference"]
    d = x.shape[1]
    phi = np.zeros(d)
    for _ in range(n):
        order = rng.permutation(d)
        path = np.tile(base.iloc[rng.integers(len(base))].values, (d + 1, 1))
        for k, j in enumerate(order):
            path[k + 1:, j] = x.iat[0, j]
        phi[order] += np.diff(art["classifier"].predict_proba(pd.DataFrame(path, columns=x.columns))[:, 1])
    return pd.Series(phi / n, index=x.columns)


if page == "Vue d'ensemble":
    c = st.columns(4)
    c[0].metric("Observations", 569)
    c[1].metric("Variables initiales", len(names))
    c[2].metric("ROC-AUC (test)", f"{art['test_auc']:.3f}")
    c[3].metric("Groupes K-means", art["kmeans_k"])
    st.subheader("Objectifs Data Science")
    for col, title, text in zip(st.columns(3), ["Classification", "Segmentation", "Régression"],
                                ["Prédire si une tumeur est bénigne ou maligne.", "Regrouper des tumeurs similaires sans utiliser le diagnostic.", "Estimer worst concavity à partir des dix variables moyennes."]):
        with col.container(border=True):
            st.markdown(f"**{title}**\n\n{text}")
    st.subheader("Méthodologie CRISP-DM")
    st.markdown("Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment → XAI")

elif page == "Classification":
    result = st.container()
    st.subheader("Mesures de la tumeur")
    row = inputs(names, 3)
    if (row[["mean radius", "mean perimeter", "worst perimeter"]] <= 0).any().any():
        result.warning("Le rayon moyen et les périmètres doivent être supérieurs à zéro.")
    else:
        p = float(art["classifier"].predict_proba(add_features(row))[0, 1])
        a, b = result.columns(2)
        a.metric("Probabilité estimée de malignité", f"{p:.1%}")
        b.metric("Seuil de décision", f"{art['threshold']:.1%}")
        if p >= art["threshold"]:
            result.error("**Suspicion de malignité** (résultat expérimental)")
        else:
            result.success("**Profil bénin** (résultat expérimental)")
        result.progress(min(max(p, 0.0), 1.0))

elif page == "Segmentation K-means":
    row = X_test.iloc[[case]]
    z = art["cluster_scaler"].transform(art["cluster_selector"].transform(add_features(row)))
    a, b = st.columns(2)
    a.metric("Groupe attribué", f"Groupe {int(art['kmeans'].predict(z)[0])}")
    b.metric("Silhouette (entraînement)", f"{art['silhouette']:.3f}")
    st.info("K-means regroupe des profils semblables sans connaître le diagnostic. Un groupe n'est donc pas un diagnostic.")
    st.dataframe(row[["mean radius", "mean texture", "mean concavity", "worst concavity"]], hide_index=True, width="stretch")

elif page == "Régression":
    result = st.container()
    st.subheader("Les dix variables moyennes")
    row = inputs(means, 2)
    a, b = result.columns(2)
    a.metric("worst concavity prédite", f"{float(art['regressor'].predict(row[means])[0]):.4f}")
    b.metric("worst concavity du cas", f"{X_test.at[case, 'worst concavity']:.4f}")

else:
    row = X_test.iloc[[case]]
    st.metric("Probabilité de malignité du cas", f"{float(art['classifier'].predict_proba(add_features(row))[0, 1]):.1%}")
    local, general = st.tabs(["Ce cas (Shapley)", "Global (permutation)"])
    with local:
        phi = shapley(row)
        bars(phi[phi.abs().sort_values().tail(10).index], "Contributions à la probabilité de malignité", "Contribution")
        st.caption("Rouge : augmente la probabilité. Vert : la diminue. Explication approximative, non causale.")
    with general:
        fig = px.bar(x=art["global_importance"].head(10)[::-1].values, y=art["global_importance"].head(10)[::-1].index,
                     orientation="h", labels={"x": "Baisse du ROC-AUC", "y": ""})
        fig.update_traces(marker_color="#175a86")
        st.plotly_chart(fig, width="stretch")
