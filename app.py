import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.express as px
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train import add_features, main

st.set_page_config(page_title="Breast Cancer AI | CRISP-DM", page_icon="🧬", layout="wide")

@st.cache_resource(show_spinner="Préparation des modèles ML (premier lancement)...")
def load_artifacts():
    path = ROOT / "models" / "artifacts.joblib"
    if not path.exists():
        main()
    return joblib.load(path)

art = load_artifacts()
data = load_breast_cancer(as_frame=True)
df = data.frame.copy()
df["malignant"] = 1 - df["target"]
df = df.drop(columns="target")
feature_names = art["feature_names"]
medians = art["training_medians"]

st.markdown("""
<style>
.main {background:#f7f9fc;}
.block-container {padding-top:2rem; max-width:1400px;}
.hero {padding:1.5rem 1.8rem; border-radius:18px; background:linear-gradient(120deg,#101d3a,#183f68); color:white;}
.hero h1 {color:white; margin:0;}
.hero p {color:#dbeafe; margin:.4rem 0 0 0;}
div[data-testid="stMetric"] {background:white;padding:15px;border:1px solid #e5eaf2;border-radius:12px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🧬 Breast Cancer AI</h1><p>Machine Learning avancé · Classification · Segmentation · Régression · Explainable AI</p></div>', unsafe_allow_html=True)
st.caption("Prototype académique basé sur Breast Cancer Wisconsin (Diagnostic) — scikit-learn")

with st.sidebar:
    st.title("Navigation")
    page = st.radio("Choisir un module", ["Vue d'ensemble", "Classification", "Segmentation K-means", "Régression", "Explainable AI"])
    st.divider()
    st.info("Données de démonstration uniquement. Cette application ne constitue pas un outil de diagnostic médical.")

if page == "Vue d'ensemble":
    st.subheader("Tableau de bord du projet")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Observations", "569")
    c2.metric("Variables initiales", "30")
    c3.metric("ROC-AUC test (notebook pipeline)", f"{art['test_auc']:.3f}")
    c4.metric("Clusters retenus", str(art["kmeans_k"]))
    st.markdown("### Les trois objectifs Data Science")
    a,b,c = st.columns(3)
    a.info("**Classification**\n\nPrédire la classe bénigne ou maligne à partir de 30 mesures.")
    b.info("**Segmentation**\n\nRegrouper les observations par similarité avec K-means.")
    c.info("**Régression**\n\nEstimer `worst concavity` à partir des 10 variables moyennes.")
    st.markdown("### Parcours CRISP-DM")
    st.write("Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment → XAI")
    st.success("Les modèles sont chargés et prêts à effectuer des prédictions.")

elif page == "Classification":
    st.subheader("Classification d'une observation")
    st.write("Saisissez les 30 caractéristiques numériques. Pour la démonstration, vous pouvez charger une observation existante du jeu de données.")
    sample_choice = st.selectbox("Exemple du dataset", ["Saisie manuelle", "Observation bénigne (exemple)", "Observation maligne (exemple)"])
    if sample_choice == "Observation bénigne (exemple)":
        initial = df[df.malignant == 0].iloc[0][feature_names]
    elif sample_choice == "Observation maligne (exemple)":
        initial = df[df.malignant == 1].iloc[0][feature_names]
    else:
        initial = medians[feature_names]
    with st.form("classification_form"):
        cols = st.columns(3)
        values = {}
        for i, name in enumerate(feature_names):
            with cols[i % 3]:
                values[name] = st.number_input(name, value=float(initial[name]), format="%.6f", key=f"clf_{name}")
        submitted = st.form_submit_button("Lancer la prédiction", type="primary", use_container_width=True)
    if submitted:
        row = pd.DataFrame([[values[n] for n in feature_names]], columns=feature_names)
        row_fe = add_features(row)
        proba = float(art["classifier"].predict_proba(row_fe)[0,1])
        pred = int(proba >= art["threshold"])
        left,right = st.columns([1,2])
        with left:
            st.metric("Probabilité estimée de malignité", f"{proba:.1%}")
            st.metric("Seuil de décision du projet", f"{art['threshold']:.3f}")
        with right:
            if pred:
                st.error("Résultat du modèle : classe MALIGNE")
            else:
                st.success("Résultat du modèle : classe BÉNIGNE")
            st.progress(min(max(proba,0),1))
            st.caption("Résultat algorithmique expérimental, à ne jamais interpréter comme un diagnostic.")
        st.session_state["last_row"] = row
        st.session_state["last_proba"] = proba

elif page == "Segmentation K-means":
    st.subheader("Segmentation non supervisée")
    st.write("K-means affecte l'observation au cluster le plus proche après les mêmes transformations apprises sur le train.")
    demo_idx = st.selectbox("Observation de démonstration", list(range(10)))
    row = df.iloc[[demo_idx]][feature_names]
    row_fe = add_features(row)
    selected = art["cluster_selector"].transform(row_fe)
    z = art["cluster_scaler"].transform(selected)
    cluster = int(art["kmeans"].predict(z)[0])
    c1,c2 = st.columns(2)
    c1.metric("Cluster attribué", f"Cluster {cluster}")
    c2.metric("Nombre de clusters", str(art["kmeans_k"]))
    st.info("La segmentation n'utilise pas la variable diagnostic pour construire les groupes. Le diagnostic sert uniquement à interpréter les clusters.")
    st.dataframe(pd.DataFrame({"Mesure": ["mean radius","mean texture","mean concavity","worst concavity"],
                               "Valeur de l'observation": [float(row.iloc[0][x]) for x in ["mean radius","mean texture","mean concavity","worst concavity"]]}), use_container_width=True)
    st.caption(f"Silhouette du modèle sur l'entraînement : {art['silhouette']:.3f}")

elif page == "Régression":
    st.subheader("Prédiction de worst concavity")
    st.write("Le modèle utilise les dix variables commençant par `mean`.")
    with st.form("reg_form"):
        cols = st.columns(2)
        values = {}
        for i, name in enumerate(art["mean_cols"]):
            with cols[i % 2]:
                values[name] = st.number_input(name, value=float(medians[name]), format="%.6f", key=f"reg_{name}")
        submitted = st.form_submit_button("Prédire worst concavity", type="primary", use_container_width=True)
    if submitted:
        row = pd.DataFrame([[values[n] for n in art["mean_cols"]]], columns=art["mean_cols"])
        result = float(art["regressor"].predict(row)[0])
        st.metric("Valeur estimée de worst concavity", f"{result:.5f}")
        st.caption("Estimation expérimentale sur le jeu de données académique.")

elif page == "Explainable AI":
    st.subheader("Explainable AI — comprendre les variables influentes")
    st.markdown("### Importance globale — permutation")
    imp = art["global_importance"].head(12).sort_values()
    fig = px.bar(x=imp.values, y=imp.index, orientation="h",
                 labels={"x":"Baisse du ROC-AUC après permutation", "y":"Variable"},
                 title="Top 12 des variables les plus influentes")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Une valeur élevée signifie que mélanger cette variable dégrade davantage le ROC-AUC du modèle.")
    st.markdown("### Explication locale — valeurs de Shapley approximatives")
    st.write("Choisissez une observation de démonstration. Les contributions sont estimées par échantillonnage, selon l'implémentation du notebook.")
    idx = st.selectbox("Observation à expliquer", list(range(20)), key="xai_idx")
    x = add_features(df.iloc[[idx]][feature_names])
    base = art["train_reference"]
    rng = np.random.default_rng(42)
    n = 80
    cols = list(x.columns)
    d = len(cols)
    phi = np.zeros(d)
    xarr = x.iloc[0].values
    for _ in range(n):
        order = rng.permutation(d)
        ref = base.iloc[rng.integers(len(base))].values
        path = np.tile(ref, (d+1,1))
        for k,j in enumerate(order):
            path[k+1:,j] = xarr[j]
        probs = art["classifier"].predict_proba(pd.DataFrame(path, columns=cols))[:,1]
        phi[order] += np.diff(probs)
    phi = phi/n
    top_idx = np.argsort(np.abs(phi))[-10:]
    exp = pd.DataFrame({"Variable":[cols[i] for i in top_idx], "Contribution":phi[top_idx]}).sort_values("Contribution")
    fig2 = px.bar(exp, x="Contribution", y="Variable", orientation="h",
                  color="Contribution", color_continuous_scale="RdBu",
                  title="Contributions locales à la probabilité de malignité")
    st.plotly_chart(fig2, use_container_width=True)
    p = float(art["classifier"].predict_proba(x)[0,1])
    st.metric("Probabilité estimée pour cette observation", f"{p:.1%}")
    st.caption("Contributions positives : augmentent la probabilité estimée. Contributions négatives : la diminuent. Explication approximative, non causale.")
