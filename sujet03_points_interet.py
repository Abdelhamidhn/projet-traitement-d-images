"""
Sujet 3 — Points d'intérêt et descripteurs (Harris, SIFT, ORB)
Module : Traitement numérique d'images (2026/2027)
Groupe G9 : Sabir Ben Daoud, Abdelhamid Hassani, Mohamed Azirar
Enseignant : Pr. Othmane Farhaoui — FS Errachidia, UMI

Ce script exécute les expérimentations demandées :
1. Calcul manuel et vérification NumPy de la matrice de structure de Harris sur un bloc 5x5.
2. Détection de points d'intérêt avec Harris et ORB sur une image réelle.
3. Appariement (matching) entre deux vues (rotation et changement d'échelle) avec SIFT et ORB
   et filtrage par le test du rapport de Lowe.
4. Mesure du nombre de bons appariements et du temps d'exécution selon la transformation.
5. Illustration des cas d'échec (surface sans texture et motifs répétitifs).
6. Sauvegarde des figures (Plan B) dans le dossier results_plan_b/.
"""

import os
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Configuration des dossiers
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = os.path.join(BASE_DIR, "images", "porte_archi.jpg")
OUT_DIR = os.path.join(BASE_DIR, "results_plan_b")
os.makedirs(OUT_DIR, exist_ok=True)


def demo_harris_5x5():
    """Exemple pédagogique : calcul de la matrice de structure M sur une matrice 5x5."""
    print("\n=== 1. ILLUSTRATION SUR UNE MATRICE 5x5 (COIN SYNTHÉTIQUE) ===")
    patch = np.array([
        [10, 10, 10, 10, 10],
        [10, 10, 10, 10, 10],
        [10, 10, 200, 200, 200],
        [10, 10, 200, 200, 200],
        [10, 10, 200, 200, 200],
    ], dtype=np.float32)

    # Gradients discrets par différences finies centrées
    Ix = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)

    # Éléments de la matrice de structure M sur la fenêtre 3x3 centrale
    Ixx = np.sum(Ix[1:4, 1:4] ** 2)
    Iyy = np.sum(Iy[1:4, 1:4] ** 2)
    Ixy = np.sum(Ix[1:4, 1:4] * Iy[1:4, 1:4])

    det_M = Ixx * Iyy - Ixy ** 2
    trace_M = Ixx + Iyy
    k = 0.04
    R = det_M - k * (trace_M ** 2)

    print(f"Somme Ixx = {Ixx:.1f}, Iyy = {Iyy:.1f}, Ixy = {Ixy:.1f}")
    print(f"det(M) = {det_M:.2e}, trace(M) = {trace_M:.2e}, Réponse R = {R:.2e} (> 0 => COIN)")
    return patch, Ix, Iy, R


def detect_harris_and_orb(img_bgr):
    """Détecte les coins avec Harris puis les points clés avec ORB."""
    print("\n=== 2. DÉTECTION : HARRIS VS ORB ===")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = np.float32(gray)

    # Détecteur de Harris
    t0 = time.perf_counter()
    dst = cv2.cornerHarris(gray_f, blockSize=2, ksize=3, k=0.04)
    dst_dilated = cv2.dilate(dst, None)
    seuil = 0.01 * dst_dilated.max()
    harris_mask = dst_dilated > seuil
    n_harris = int(np.sum(harris_mask))
    t_harris = (time.perf_counter() - t0) * 1000.0

    img_harris = img_bgr.copy()
    img_harris[harris_mask] = [0, 0, 255]  # Rouge en BGR

    # Détecteur ORB (FAST + orientation)
    t0 = time.perf_counter()
    orb = cv2.ORB_create(nfeatures=1000)
    kp_orb, _ = orb.detectAndCompute(gray, None)
    t_orb = (time.perf_counter() - t0) * 1000.0

    img_orb = cv2.drawKeypoints(
        img_bgr, kp_orb, None, color=(0, 200, 80), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    print(f"Harris : {n_harris} pixels coins détectés en {t_harris:.2f} ms")
    print(f"ORB    : {len(kp_orb)} points clés détectés en {t_orb:.2f} ms")

    # Sauvegarde figure Plan B
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 6.8), dpi=180)
    axes[0].imshow(cv2.cvtColor(img_harris, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Détecteur de Harris ({n_harris} pts, {t_harris:.1f} ms)")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(img_orb, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Détecteur ORB ({len(kp_orb)} pts, {t_orb:.1f} ms)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_harris_vs_orb.png"), bbox_inches="tight")
    plt.close(fig)

    return n_harris, t_harris, len(kp_orb), t_orb


def transform_image(img, angle=0.0, scale=1.0):
    """Applique une rotation et un changement d'échelle autour du centre."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def match_descriptors(img1, img2, method="SIFT", ratio=0.75):
    """Apparie deux images avec SIFT ou ORB + test du rapport de Lowe."""
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    t0 = time.perf_counter()
    if method == "SIFT":
        detector = cv2.SIFT_create(nfeatures=1000)
        norm = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=1000)
        norm = cv2.NORM_HAMMING

    kp1, des1 = detector.detectAndCompute(g1, None)
    kp2, des2 = detector.detectAndCompute(g2, None)

    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return kp1, kp2, [], 0.0

    bf = cv2.BFMatcher(norm)
    knn_matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                good_matches.append(m)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return kp1, kp2, good_matches, elapsed_ms


def run_experiments(img_bgr):
    """Teste plusieurs rotations, échelles et ratios de Lowe."""
    print("\n=== 3. EXPÉRIMENTATIONS : ROTATION, ÉCHELLE ET RATIO DE LOWE ===")

    rotations = [0, 15, 45, 90]
    scales = [0.5, 0.75, 1.0, 1.5]
    ratios = [0.60, 0.75, 0.90]

    rot_results = {"angle": [], "SIFT": [], "ORB": [], "t_SIFT": [], "t_ORB": []}
    for ang in rotations:
        img_t = transform_image(img_bgr, angle=ang, scale=1.0)
        _, _, m_sift, t_sift = match_descriptors(img_bgr, img_t, "SIFT", ratio=0.75)
        _, _, m_orb, t_orb = match_descriptors(img_bgr, img_t, "ORB", ratio=0.75)
        rot_results["angle"].append(ang)
        rot_results["SIFT"].append(len(m_sift))
        rot_results["ORB"].append(len(m_orb))
        rot_results["t_SIFT"].append(t_sift)
        rot_results["t_ORB"].append(t_orb)
        print(
            f"Rotation {ang:2d}° -> SIFT: {len(m_sift):3d} bons appariements ({t_sift:.1f} ms) | "
            f"ORB: {len(m_orb):3d} bons appariements ({t_orb:.1f} ms)"
        )

    scale_results = {"scale": [], "SIFT": [], "ORB": [], "t_SIFT": [], "t_ORB": []}
    for sc in scales:
        img_t = transform_image(img_bgr, angle=0, scale=sc)
        _, _, m_sift, t_sift = match_descriptors(img_bgr, img_t, "SIFT", ratio=0.75)
        _, _, m_orb, t_orb = match_descriptors(img_bgr, img_t, "ORB", ratio=0.75)
        scale_results["scale"].append(sc)
        scale_results["SIFT"].append(len(m_sift))
        scale_results["ORB"].append(len(m_orb))
        scale_results["t_SIFT"].append(t_sift)
        scale_results["t_ORB"].append(t_orb)
        print(
            f"Échelle {sc:.2f}x -> SIFT: {len(m_sift):3d} bons appariements ({t_sift:.1f} ms) | "
            f"ORB: {len(m_orb):3d} bons appariements ({t_orb:.1f} ms)"
        )

    print("\nVariation du ratio de Lowe (rotation 45°) :")
    img_45 = transform_image(img_bgr, angle=45, scale=1.0)
    for r in ratios:
        _, _, m_sift, _ = match_descriptors(img_bgr, img_45, "SIFT", ratio=r)
        _, _, m_orb, _ = match_descriptors(img_bgr, img_45, "ORB", ratio=r)
        print(f"  Ratio {r:.2f} -> SIFT: {len(m_sift):3d} | ORB: {len(m_orb):3d}")

    # Visualisation appariement rotation 45° (SIFT vs ORB)
    kp1_s, kp2_s, m_s, _ = match_descriptors(img_bgr, img_45, "SIFT", ratio=0.75)
    kp1_o, kp2_o, m_o, _ = match_descriptors(img_bgr, img_45, "ORB", ratio=0.75)

    vis_sift = cv2.drawMatches(
        img_bgr, kp1_s, img_45, kp2_s, sorted(m_s, key=lambda x: x.distance)[:40],
        None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    vis_orb = cv2.drawMatches(
        img_bgr, kp1_o, img_45, kp2_o, sorted(m_o, key=lambda x: x.distance)[:40],
        None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    fig, axes = plt.subplots(2, 1, figsize=(5.6, 6.8), dpi=180)
    axes[0].imshow(cv2.cvtColor(vis_sift, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"SIFT (45°) : {len(m_s)} appariements", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(vis_orb, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"ORB (45°) : {len(m_o)} appariements", fontsize=10)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_appariement_rotation_45.png"), bbox_inches="tight")
    plt.close(fig)

    # Visualisation appariement échelle 0.5x (SIFT vs ORB)
    img_05 = transform_image(img_bgr, angle=0, scale=0.5)
    kp1_s, kp2_s, m_s05, _ = match_descriptors(img_bgr, img_05, "SIFT", ratio=0.75)
    kp1_o, kp2_o, m_o05, _ = match_descriptors(img_bgr, img_05, "ORB", ratio=0.75)

    vis_sift_05 = cv2.drawMatches(
        img_bgr, kp1_s, img_05, kp2_s, sorted(m_s05, key=lambda x: x.distance)[:40],
        None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    vis_orb_05 = cv2.drawMatches(
        img_bgr, kp1_o, img_05, kp2_o, sorted(m_o05, key=lambda x: x.distance)[:40],
        None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    fig, axes = plt.subplots(2, 1, figsize=(5.6, 6.8), dpi=180)
    axes[0].imshow(cv2.cvtColor(vis_sift_05, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"SIFT (0.5x) : {len(m_s05)} appariements", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(vis_orb_05, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"ORB (0.5x) : {len(m_o05)} appariements", fontsize=10)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_appariement_echelle_05.png"), bbox_inches="tight")
    plt.close(fig)

    # Graphique récapitulatif de robustesse
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=180)
    axes[0].plot(rot_results["angle"], rot_results["SIFT"], "o-", lw=2, label="SIFT", color="#1D4ED8")
    axes[0].plot(rot_results["angle"], rot_results["ORB"], "s--", lw=2, label="ORB", color="#D97706")
    axes[0].set_xlabel("Angle de rotation (°)")
    axes[0].set_ylabel("Bons appariements")
    axes[0].set_title("Robustesse à la rotation")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(scale_results["scale"], scale_results["SIFT"], "o-", lw=2, label="SIFT", color="#1D4ED8")
    axes[1].plot(scale_results["scale"], scale_results["ORB"], "s--", lw=2, label="ORB", color="#D97706")
    axes[1].set_xlabel("Facteur d'échelle")
    axes[1].set_ylabel("Bons appariements")
    axes[1].set_title("Robustesse au changement d'échelle")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_courbe_robustesse.png"), bbox_inches="tight")
    plt.close(fig)

    return rot_results, scale_results


def demo_failure_cases():
    """Illustre les deux cas d'échec classiques : surface sans texture et motif répétitif."""
    print("\n=== 4. CAS D'ÉCHEC : SANS TEXTURE ET MOTIFS RÉPÉTITIFS ===")
    # 1. Image quasi-uniforme (mur lisse + léger dégradé)
    smooth = np.tile(np.linspace(180, 210, 400, dtype=np.uint8), (300, 1))
    smooth_bgr = cv2.cvtColor(smooth, cv2.COLOR_GRAY2BGR)
    sift = cv2.SIFT_create()
    kp_smooth, _ = sift.detectAndCompute(smooth, None)

    # 2. Motif répétitif (damier)
    tile = np.zeros((300, 400), dtype=np.uint8)
    for r in range(0, 300, 40):
        for c in range(0, 400, 40):
            if ((r // 40) + (c // 40)) % 2 == 0:
                tile[r:r + 40, c:c + 40] = 230
    tile_bgr = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    tile_rot = transform_image(tile_bgr, angle=15, scale=1.0)
    kp1_t, kp2_t, good_t, _ = match_descriptors(tile_bgr, tile_rot, "SIFT", ratio=0.75)

    print(f"Surface sans texture : {len(kp_smooth)} points SIFT détectés")
    print(f"Motif répétitif (damier) : {len(kp1_t)} pts détectés -> {len(good_t)} appariements retenus (ambiguïté)")

    fig, axes = plt.subplots(2, 1, figsize=(5.6, 6.8), dpi=180)
    axes[0].imshow(cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Surface sans texture : {len(kp_smooth)} points SIFT")
    axes[0].axis("off")

    vis_tile = cv2.drawMatches(
        tile_bgr, kp1_t, tile_rot, kp2_t, good_t[:25],
        None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    axes[1].imshow(cv2.cvtColor(vis_tile, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Motif répétitif : {len(good_t)}/{len(kp1_t)} appariements (ambiguïté)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_cas_echec.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    if not os.path.exists(IMG_PATH):
        raise FileNotFoundError(f"Image introuvable : {IMG_PATH}")

    img_bgr = cv2.imread(IMG_PATH)
    print(f"Image chargée : {IMG_PATH} ({img_bgr.shape[1]}x{img_bgr.shape[0]} px)")

    demo_harris_5x5()
    detect_harris_and_orb(img_bgr)
    run_experiments(img_bgr)
    demo_failure_cases()
    print(f"\nToutes les figures Plan B ont été enregistrées dans : {OUT_DIR}")


if __name__ == "__main__":
    main()
