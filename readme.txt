SUJET 3 — POINTS D'INTERET ET DESCRIPTEURS (HARRIS, SIFT, ORB)

Module : Traitement numerique d'images — Licence Informatique Appliquee (Digitalisation), 2026/2027
Enseignant : Pr. Othmane Farhaoui — Universite Moulay Ismail, FS Errachidia
Groupe G9 : Sabir Ben Daoud, Abdelhamid Hassani, Mohamed Azirar

1. OBJECTIF
Mettre en oeuvre et comparer les detecteurs et descripteurs de points d'interet (Harris, SIFT, ORB) ainsi que l'appariement par distance avec le test du rapport de Lowe sous differentes transformations (rotation, changement d'echelle) et analyser leurs cas d'echec.

2. CONTENU DU PROJET
- Presentation_Sujet03_Points_Interet.pdf : support de presentation (PDF obligatoire).
- Presentation_Sujet03_Points_Interet.pptx : fichier source PowerPoint.
- sujet03_points_interet.py : script Python principal (matrice 5x5, Harris vs ORB, SIFT vs ORB sous rotation/echelle, cas d'echec, generation des figures Plan B).
- sujet03_points_interet.ipynb : notebook Jupyter / Google Colab autonome.
- app_desktop.py : application de bureau externe (Tkinter) avec curseurs interactifs et chargement d'image.
- Lancer_Application.bat : lanceur double-clic Windows pour app_desktop.py.
- app_streamlit.py : application web interactive facultative (Streamlit).
- images/porte_archi.jpg : image d'essai architecturale legere (800 x 600 px).
- results_plan_b/ : captures et graphiques enregistres (Plan B pour la soutenance).
- REFERENCES.md : liste des references bibliographiques.
- requirements.txt : dependances Python.

3. INSTALLATION ET EXECUTION
Installation des bibliotheques :
    python -m pip install -r requirements.txt

Execution du script principal (et generation des figures Plan B) :
    python sujet03_points_interet.py

Lancement de l'application externe (fenetre bureau) :
    python app_desktop.py   (ou double-clic sur Lancer_Application.bat)

Lancement de l'application Streamlit (facultatif) :
    python -m streamlit run app_streamlit.py

4. BIBLIOTHEQUES NECESSAIRES
opencv-python (>= 4.8.0), numpy (>= 1.24.0), matplotlib (>= 3.7.0), streamlit (>= 1.28.0), Pillow (>= 10.0.0)

5. SOURCES PRINCIPALES
1. Harris, C., & Stephens, M. (1988). A combined corner and edge detector. Alvey Vision Conference, pp. 147-151.
2. Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints. IJCV, 60(2), 91-110.
3. Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). ORB: An efficient alternative to SIFT or SURF. IEEE ICCV, pp. 2564-2571.
4. Szeliski, R. (2022). Computer Vision: Algorithms and Applications (2e ed.). Springer, Chapitre 7.
5. OpenCV Documentation — Feature Detection and Description (docs.opencv.org).
