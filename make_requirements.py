"""
Génère requirements.txt avec les versions EXACTES installées dans votre environnement.

Pourquoi : models/final_model.joblib a été produit par vos notebooks avec ces versions. Le serveur
doit utiliser les mêmes (surtout scikit-learn), sinon le modèle peut ne pas se recharger.

Usage (avec le même Python que les notebooks) :   python make_requirements.py
"""
from importlib.metadata import PackageNotFoundError, version

PAQUETS = ["pandas", "numpy", "scikit-learn", "joblib", "dash", "plotly", "shap"]
lignes = []
for nom in PAQUETS:
    try:
        lignes.append(f"{nom}=={version(nom)}")
    except PackageNotFoundError:
        print(f"Attention : {nom} n'est pas installé, ligne ignorée")
lignes.append("gunicorn==23.0.0")  # serveur web de production (utilisé uniquement en ligne)

with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lignes) + "\n")
print("requirements.txt écrit :")
print("\n".join(lignes))
