# Sujet 3 — Points d'intérêt et descripteurs (Harris, SIFT, ORB)

**Module :** Traitement numérique d'images — Licence Informatique Appliquée (Digitalisation), 2026/2027  
**Enseignant :** Pr. Othmane Farhaoui — Université Moulay Ismaïl, FS Errachidia  
**Groupe G9 :** Sabir Ben Daoud, Abdelhamid Hassani, Mohamed Azirar  

## Objectif
Mettre en œuvre et comparer les détecteurs et descripteurs de points d'intérêt (**Harris**, **SIFT**, **ORB**) ainsi que l'appariement par distance avec le **test du rapport de Lowe** sous différentes transformations (rotation, changement d'échelle) et analyser leurs cas d'échec.

## Contenu du dépôt
- `sujet03_points_interet.py` : script Python principal (exemple $5\times 5$, Harris vs ORB, SIFT vs ORB sous rotation/échelle, cas d'échec, génération des figures Plan B).
- `sujet03_points_interet.ipynb` : notebook Jupyter / Google Colab autonome.
- `app_streamlit.py` : application interactive facultative (curseurs de paramètres et téléversement d'image).
- `images/porte_archi.jpg` : image d'essai architecturale légère ($800 \times 600$).
- `results_plan_b/` : captures et graphiques enregistrés (Plan B pour la soutenance).
- `requirements.txt` : dépendances Python.

## Installation et exécution
```bash
pip install -r requirements.txt
python sujet03_points_interet.py
```
Pour lancer l'application interactive (facultatif) :
```bash
streamlit run app_streamlit.py
```

## Bibliothèques nécessaires
- `opencv-python`, `numpy`, `matplotlib`, `streamlit`, `Pillow`

## Sources principales
1. Harris, C., & Stephens, M. (1988). *A combined corner and edge detector*. Alvey Vision Conference.
2. Lowe, D. G. (2004). *Distinctive image features from scale-invariant keypoints*. International Journal of Computer Vision (IJCV), 60(2), 91–110.
3. Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). *ORB: An efficient alternative to SIFT or SURF*. IEEE ICCV.
4. OpenCV Documentation — Feature Detection and Description (`docs.opencv.org`).
