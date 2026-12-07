"""
Application interactive Streamlit complète — Sujet 3 : Points d'intérêt et descripteurs (Harris, SIFT, ORB)
Groupe G9 : Sabir Ben Daoud, Abdelhamid Hassani, Mohamed Azirar
Lancement : streamlit run app_streamlit.py
"""

import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Sujet 3 — Harris, SIFT & ORB", layout="wide")
st.title("Points d'intérêt et descripteurs : Harris, SIFT et ORB")
st.caption("Module Traitement numérique d'images — Groupe G9 (Sabir Ben Daoud, Abdelhamid Hassani, Mohamed Azirar)")

with st.sidebar:
    st.header("Paramètres généraux")
    uploaded = st.file_uploader("Charger votre propre image", type=["jpg", "jpeg", "png"])
    methode = st.selectbox("Descripteur d'appariement", ["SIFT", "ORB"])
    angle = st.slider("Angle de rotation (°)", 0, 180, 45, step=5)
    scale = st.slider("Facteur d'échelle", 0.5, 1.5, 1.0, step=0.1)
    ratio = st.slider("Seuil du rapport de Lowe", 0.40, 0.95, 0.75, step=0.05)
    nfeatures = st.slider("Nombre max de points clés", 200, 2000, 1000, step=100)
    harris_thresh = st.slider("Seuil Harris (% du max)", 0.5, 10.0, 1.0, step=0.5) / 100.0
    harris_k = st.slider("Paramètre k de Harris", 0.02, 0.08, 0.04, step=0.01)

if uploaded is not None:
    img_rgb = np.array(Image.open(uploaded).convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
else:
    img_bgr = cv2.imread("images/porte_archi.jpg")
    if img_bgr is None:
        st.error("Image par défaut introuvable (images/porte_archi.jpg). Veuillez téléverser une image.")
        st.stop()

gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Détection Harris vs ORB",
    "2. Appariement SIFT / ORB",
    "3. Illustration Matrice 5×5",
    "4. Cas d'échec",
])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        t0 = time.perf_counter()
        dst = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=harris_k)
        dst_d = cv2.dilate(dst, None)
        mask = dst_d > harris_thresh * dst_d.max()
        t_harris = (time.perf_counter() - t0) * 1000.0
        vis_harris = img_bgr.copy()
        vis_harris[mask] = [0, 0, 255]
        st.subheader(f"Harris ({int(np.sum(mask))} pixels coins · {t_harris:.1f} ms)")
        st.image(cv2.cvtColor(vis_harris, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col2:
        t0 = time.perf_counter()
        orb_det = cv2.ORB_create(nfeatures=nfeatures)
        kp_orb, _ = orb_det.detectAndCompute(gray, None)
        t_orb = (time.perf_counter() - t0) * 1000.0
        vis_orb = cv2.drawKeypoints(img_bgr, kp_orb, None, color=(0, 200, 80), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        st.subheader(f"ORB ({len(kp_orb)} points clés · {t_orb:.1f} ms)")
        st.image(cv2.cvtColor(vis_orb, cv2.COLOR_BGR2RGB), use_container_width=True)

with tab2:
    h, w = img_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    img_trans = cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    gray_trans = cv2.cvtColor(img_trans, cv2.COLOR_BGR2GRAY)

    t0 = time.perf_counter()
    if methode == "SIFT":
        det = cv2.SIFT_create(nfeatures=nfeatures)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=nfeatures)
        norm = cv2.NORM_HAMMING

    kp1, des1 = det.detectAndCompute(gray, None)
    kp2, des2 = det.detectAndCompute(gray_trans, None)

    good = []
    if des1 is not None and des2 is not None and len(kp1) >= 2 and len(kp2) >= 2:
        bf = cv2.BFMatcher(norm)
        for pair in bf.knnMatch(des1, des2, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                good.append(pair[0])
    elapsed = (time.perf_counter() - t0) * 1000.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Points image 1", len(kp1))
    m2.metric("Bons appariements (Lowe)", len(good))
    m3.metric("Temps d'exécution", f"{elapsed:.1f} ms")

    vis_match = cv2.drawMatches(
        img_bgr, kp1, img_trans, kp2, sorted(good, key=lambda x: x.distance)[:50],
        None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    st.image(cv2.cvtColor(vis_match, cv2.COLOR_BGR2RGB), use_container_width=True)

with tab3:
    st.subheader("Calcul de la matrice de structure M sur un bloc 5×5")
    preset = st.radio("Choisir un motif 5×5", ["Coin", "Contour vertical", "Zone plate"], horizontal=True)
    if preset == "Coin":
        patch = np.array([[10,10,10,10,10],[10,10,10,10,10],[10,10,200,200,200],[10,10,200,200,200],[10,10,200,200,200]], dtype=np.float32)
    elif preset == "Contour vertical":
        patch = np.array([[10,10,200,200,200]]*5, dtype=np.float32)
    else:
        patch = np.full((5, 5), 120, dtype=np.float32)

    Ix = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    Ixx = float(np.sum(Ix[1:4, 1:4] ** 2))
    Iyy = float(np.sum(Iy[1:4, 1:4] ** 2))
    Ixy = float(np.sum(Ix[1:4, 1:4] * Iy[1:4, 1:4]))
    R = (Ixx * Iyy - Ixy ** 2) - harris_k * (Ixx + Iyy) ** 2

    c1, c2 = st.columns(2)
    with c1:
        st.write("Matrice 5×5 :", patch.astype(int))
    with c2:
        st.metric("Ixx", f"{Ixx:.2e}")
        st.metric("Iyy", f"{Iyy:.2e}")
        st.metric("Réponse R", f"{R:.2e}")

with tab4:
    st.subheader("Cas d'échec classiques (SIFT)")
    smooth = np.tile(np.linspace(180, 210, 400, dtype=np.uint8), (300, 1))
    sift = cv2.SIFT_create()
    kp_s, _ = sift.detectAndCompute(smooth, None)

    tile = np.zeros((300, 400), dtype=np.uint8)
    for r in range(0, 300, 40):
        for c in range(0, 400, 40):
            if ((r // 40) + (c // 40)) % 2 == 0:
                tile[r:r + 40, c:c + 40] = 230
    M_t = cv2.getRotationMatrix2D((200, 150), 15, 1.0)
    tile_r = cv2.warpAffine(tile, M_t, (400, 300), borderMode=cv2.BORDER_REFLECT)
    kp1_t, des1_t = sift.detectAndCompute(tile, None)
    kp2_t, des2_t = sift.detectAndCompute(tile_r, None)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    good_t = [m for m, n in bf.knnMatch(des1_t, des2_t, k=2) if m.distance < 0.75 * n.distance]

    ca, cb = st.columns(2)
    ca.image(smooth, caption=f"Surface sans texture : {len(kp_s)} points détectés", use_container_width=True)
    vis_t = cv2.drawMatches(tile, kp1_t, tile_r, kp2_t, good_t[:25], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cb.image(vis_t, caption=f"Damier répétitif : {len(good_t)}/{len(kp1_t)} appariements (ambiguïté)", use_container_width=True)
