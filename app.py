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
:root{--navy:#10243e;--blue:#2563eb;--ink:#172b4d;--muted:#64748b;--line:#e5edf6}
.stApp{background:#f3f6fb;color:var(--ink)}
[data-testid="stHeader"]{background:rgba(243,246,251,.92)}
.block-container{padding:1.7rem 2.4rem 3rem;max-width:1480px}
[data-testid="stSidebar"]{background:#10243e;border-right:1px solid #1e3a5f}
[data-testid="stSidebar"] *{color:#eaf2ff!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.55rem .7rem;border-radius:9px;margin:.12rem 0}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#1d3b60}
[data-testid="stSidebar"] hr{border-color:#294767}
.hero{position:relative;overflow:hidden;padding:2rem 2.2rem;border-radius:22px;color:white;background:linear-gradient(115deg,#10243e 0%,#174574 65%,#1676a8 100%);box-shadow:0 14px 34px rgba(16,36,62,.16);margin-bottom:1rem}
.hero:after{content:"✚";position:absolute;right:4%;top:-42px;font-size:190px;line-height:1;color:rgba(255,255,255,.055)}
.hero h1{color:white!important;font-size:2.25rem;font-weight:800;margin:0}
.hero p{color:#dbeafe!important;font-size:1rem;margin:.55rem 0 0}
.eyebrow{color:#93c5fd;font-size:.76rem;font-weight:800;letter-spacing:.13em;text-transform:uppercase}
.page-intro{margin:.3rem 0 1.25rem;color:#64748b;font-size:.96rem}
.section-title{color:#10243e;font-size:1.25rem;font-weight:800;margin:1.5rem 0 .75rem}
.metric-card,.objective-card,.crisp-card{background:white;border:1px solid #e5edf6;border-radius:16px;box-shadow:0 5px 18px rgba(15,35,65,.045)}
.metric-card{padding:1.1rem 1.2rem;min-height:116px}
.metric-label{color:#64748b;font-size:.83rem;font-weight:650}
.metric-value{color:#10243e;font-size:1.85rem;font-weight:800;margin-top:.35rem}
.metric-note{color:#94a3b8;font-size:.76rem;margin-top:.15rem}
.objective-card{padding:1.2rem;min-height:145px}
.objective-icon{font-size:1.35rem}.objective-title{color:#10243e;font-weight:800;margin:.45rem 0}
.objective-text{color:#64748b;font-size:.9rem;line-height:1.55}
.crisp-card{padding:1.15rem 1.3rem}.crisp-flow{display:flex;flex-wrap:wrap;gap:.45rem;align-items:center}
.crisp-step{background:#eff6ff;color:#174574;border:1px solid #dbeafe;border-radius:9px;padding:.55rem .7rem;font-size:.78rem;font-weight:750}
.crisp-arrow{color:#94a3b8;font-weight:800}
div[data-testid="stMetric"]{background:white;border:1px solid #e5edf6;border-radius:14px;padding:1rem 1.1rem;box-shadow:0 5px 18px rgba(15,35,65,.04)}
div[data-testid="stMetric"] label{color:#64748b!important}div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#10243e!important}
.stButton button,.stFormSubmitButton button{border-radius:10px;font-weight:750;min-height:2.7rem}
.stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"]{background:#2563eb;border-color:#2563eb}
div[data-testid="stAlert"]{border-radius:12px}div[data-testid="stDataFrame"]{border:1px solid #e5edf6;border-radius:12px;overflow:hidden}
h2,h3{color:#10243e!important}[data-testid="stCaptionContainer"]{color:#718096}hr{border-color:#e5edf6}
@media(max-width:800px){.block-container{padding:1rem 1rem 2rem}.hero{padding:1.5rem}.hero h1{font-size:1.7rem}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero"><div class="eyebrow">Plateforme de démonstration · Machine Learning avancé</div>
<h1>🧬 Breast Cancer AI</h1><p>Classification prédictive · Segmentation K-means · Régression · Explainable AI</p></div>
""", unsafe_allow_html=True)
st.markdown('<div class="page-intro">Projet académique fondé sur le jeu de données Breast Cancer Wisconsin (Diagnostic).</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧬 Breast Cancer AI")
    st.caption("Espace de démonstration")
    st.divider()
    st.markdown("### Navigation")
    page = st.radio("Choisir un module", ["Vue d'ensemble", "Classification", "Segmentation K-means", "Régression", "Explainable AI"])
    st.divider()
    st.info("Données de démonstration uniquement. Cette application ne constitue pas un outil de diagnostic médical.")

if page == "Vue d'ensemble":
    st.markdown('<div class="section-title">Vue générale du projet</div>', unsafe_allow_html=True)
    metrics = [("Observations", "569", "Échantillons analysés"), ("Variables", "30", "Caractéristiques initiales"), ("ROC-AUC", f"{art['test_auc']:.3f}", "Performance du pipeline de test"), ("Clusters", str(art["kmeans_k"]), "Groupes K-means retenus")]
    cols = st.columns(4)
    for col, (label, value, note) in zip(cols, metrics):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Les trois objectifs Data Science</div>', unsafe_allow_html=True)
    a,b,c = st.columns(3)
    with a:
        st.markdown('<div class="objective-card"><div class="objective-icon">🎯</div><div class="objective-title">Classification supervisée</div><div class="objective-text">Prédire si une observation appartient à la classe bénigne ou maligne à partir de ses caractéristiques cellulaires.</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="objective-card"><div class="objective-icon">🧩</div><div class="objective-title">Segmentation K-means</div><div class="objective-text">Identifier des groupes d’observations similaires sans utiliser le diagnostic pour construire les clusters.</div></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="objective-card"><div class="objective-icon">📈</div><div class="objective-title">Régression</div><div class="objective-text">Estimer la variable <b>worst concavity</b> à partir des dix variables moyennes.</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Méthodologie CRISP-DM</div>', unsafe_allow_html=True)
    st.markdown("<div class='crisp-card'><div class='crisp-flow'><span class='crisp-step'>01 · Business Understanding</span><span class='crisp-arrow'>›</span><span class='crisp-step'>02 · Data Understanding</span><span class='crisp-arrow'>›</span><span class='crisp-step'>03 · Data Preparation</span><span class='crisp-arrow'>›</span><span class='crisp-step'>04 · Modeling</span><span class='crisp-arrow'>›</span><span class='crisp-step'>05 · Evaluation</span><span class='crisp-arrow'>›</span><span class='crisp-step'>06 · Deployment</span><span class='crisp-arrow'>›</span><span class='crisp-step'>07 · XAI</span></div></div>", unsafe_allow_html=True)
    st.write("")
    st.success("Les modèles sont chargés et prêts à effectuer des prédictions.")
    st.caption("Important : cette application est un prototype académique. Elle ne constitue pas un outil de diagnostic médical.")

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
