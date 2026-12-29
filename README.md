# Breast Cancer AI — Déploiement Streamlit

## Lancer localement
<<<<<<< HEAD
1. Installer Python 3.12.
=======
1. Installer Python 3.10 ou 3.11.
>>>>>>> d0248ae77d21d39144c675e327762e5642e2e057
2. Ouvrir un terminal dans ce dossier.
3. Créer un environnement virtuel (recommandé) :
   - Windows : `py -m venv .venv` puis `.venv\\Scripts\\activate`
   - macOS/Linux : `python -m venv .venv` puis `source .venv/bin/activate`
4. Installer : `pip install -r requirements.txt`
5. Lancer : `streamlit run app.py`

Au premier lancement, les modèles sont entraînés automatiquement et sauvegardés dans `models/artifacts.joblib`. Ce premier démarrage peut prendre quelques minutes. Les lancements suivants réutilisent les artefacts.

## Déployer sur Streamlit Community Cloud
1. Décompresser ce dossier et pousser son contenu dans un dépôt GitHub.
2. Ouvrir https://share.streamlit.io/ et se connecter avec GitHub.
3. Choisir le dépôt, la branche et `app.py` comme fichier principal.
<<<<<<< HEAD
4. Dans les réglages avancés, choisir Python 3.12, puis déployer. Le premier lancement entraîne les modèles; attendre la fin de cette étape.
=======
4. Déployer. Le premier lancement entraîne les modèles; attendre la fin de cette étape.
>>>>>>> d0248ae77d21d39144c675e327762e5642e2e057

## Contenu
- `app.py` : interface web Streamlit.
- `train.py` : entraînement et sauvegarde des modèles.
<<<<<<< HEAD
- `features.py` : transformations partagées.
- `.streamlit/config.toml` : thème clair.
=======
>>>>>>> d0248ae77d21d39144c675e327762e5642e2e057
- `requirements.txt` : dépendances.
- `models/` : répertoire de sauvegarde automatique des artefacts.

## Fidélité au notebook
Le déploiement reprend le dataset Breast Cancer Wisconsin de scikit-learn, l'inversion de la cible (1=maligne), les cinq variables dérivées, le sélecteur de corrélation, l'ANN (100,50; alpha=0.01), le seuil réglé par validation croisée hors pli pour un recall cible de 0.97, K-means choisi par silhouette et l'ANN de régression sélectionné par GridSearchCV.
La page XAI affiche l'importance par permutation et une approximation locale des valeurs de Shapley, dans l'esprit du notebook.

**Limite importante :** outil pédagogique, pas dispositif médical; ne pas saisir de données personnelles ou médicales réelles.
