"""
Application de bureau autonome (fenêtre externe) — Sujet 3 : Harris, SIFT & ORB
Groupe G9 : Sabir Ben Daoud, Abdelhamid Hassani, Mohamed Azirar

Lancement direct (y compris avec le bouton ▶ de VS Code) :
    python app_desktop.py
"""

import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMG = os.path.join(BASE_DIR, "images", "porte_archi.jpg")


def load_image_safe(path: str, max_dim: int = 1000):
    """Charge une image via Pillow (supporte les chemins Windows avec accents, EXIF, PNG/RGBA) et redimensionne si besoin."""
    pil_img = Image.open(path)
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = pil_img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class PointsInteretApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Sujet 3 — Points d'intérêt et descripteurs (Harris, SIFT, ORB)")
        self.root.geometry("1200x760")
        self.root.configure(bg="#f8fafc")

        self.img_bgr = None
        self.photo_refs = {}

        self._build_ui()
        self._load_default_image()

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#0f172a", padx=16, pady=10)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Points d'intérêt et descripteurs — Harris, SIFT & ORB",
            font=("Segoe UI", 14, "bold"),
            fg="#ffffff",
            bg="#0f172a",
        ).pack(side="left")
        tk.Label(
            header,
            text="Groupe G9 · FS Errachidia",
            font=("Segoe UI", 10),
            fg="#94a3b8",
            bg="#0f172a",
        ).pack(side="right")

        body = tk.Frame(self.root, bg="#f8fafc")
        body.pack(fill="both", expand=True, padx=12, pady=12)

        ctrl = tk.LabelFrame(body, text=" Paramètres ", font=("Segoe UI", 10, "bold"), bg="#ffffff", padx=12, pady=10)
        ctrl.pack(side="left", fill="y", padx=(0, 12))

        tk.Button(
            ctrl,
            text="Charger une image...",
            command=self._choose_image,
            bg="#0369a1",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=10,
            pady=6,
            cursor="hand2",
        ).pack(fill="x", pady=(0, 6))

        tk.Button(
            ctrl,
            text="Image par défaut (porte_archi)",
            command=self._load_default_image,
            bg="#e2e8f0",
            fg="#0f172a",
            font=("Segoe UI", 9),
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
        ).pack(fill="x", pady=(0, 12))

        tk.Label(ctrl, text="Mode d'analyse :", bg="#ffffff", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.mode_var = tk.StringVar(value="Détection Harris vs ORB")
        mode_cb = ttk.Combobox(
            ctrl,
            textvariable=self.mode_var,
            values=["Détection Harris vs ORB", "Appariement SIFT", "Appariement ORB"],
            state="readonly",
            width=26,
        )
        mode_cb.pack(fill="x", pady=(4, 12))
        mode_cb.bind("<<ComboboxSelected>>", lambda e: self._update_view())

        self.harris_thresh = self._add_slider(ctrl, "Seuil Harris (%)", 0.5, 10.0, 1.0, 0.5)
        self.harris_k = self._add_slider(ctrl, "Paramètre k (Harris)", 0.02, 0.08, 0.04, 0.01)
        self.nfeatures = self._add_slider(ctrl, "Max points clés (SIFT/ORB)", 200, 2000, 1000, 100)
        self.angle = self._add_slider(ctrl, "Angle de rotation (°)", 0, 180, 45, 5)
        self.scale = self._add_slider(ctrl, "Facteur d'échelle", 0.5, 1.5, 1.0, 0.1)
        self.lowe_ratio = self._add_slider(ctrl, "Ratio de Lowe", 0.40, 0.95, 0.75, 0.05)

        tk.Button(
            ctrl,
            text="Exécuter / Actualiser",
            command=self._update_view,
            bg="#d97706",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=10,
            pady=8,
            cursor="hand2",
        ).pack(fill="x", pady=(12, 8))

        self.info_label = tk.Label(
            ctrl,
            text="",
            bg="#f1f5f9",
            fg="#0f172a",
            font=("Consolas", 9),
            justify="left",
            padx=8,
            pady=8,
            wraplength=220,
        )
        self.info_label.pack(fill="x", pady=(4, 0))

        self.view_frame = tk.Frame(body, bg="#ffffff", relief="solid", bd=1)
        self.view_frame.pack(side="right", fill="both", expand=True)

        self.title_out = tk.Label(
            self.view_frame,
            text="",
            bg="#ffffff",
            fg="#0f172a",
            font=("Segoe UI", 11, "bold"),
            pady=8,
        )
        self.title_out.pack(fill="x")

        self.img_label = tk.Label(self.view_frame, bg="#ffffff")
        self.img_label.pack(fill="both", expand=True, padx=10, pady=10)

    def _add_slider(self, parent, label, frm, to, init, res):
        tk.Label(parent, text=label, bg="#ffffff", font=("Segoe UI", 9)).pack(anchor="w")
        var = tk.DoubleVar(value=init)
        sc = tk.Scale(
            parent,
            variable=var,
            from_=frm,
            to=to,
            resolution=res,
            orient="horizontal",
            bg="#ffffff",
            highlightthickness=0,
            length=210,
        )
        sc.pack(fill="x", pady=(0, 6))
        return var

    def _load_default_image(self):
        if not os.path.exists(DEFAULT_IMG):
            messagebox.showerror("Erreur", f"Image introuvable : {DEFAULT_IMG}")
            return
        try:
            self.img_bgr = load_image_safe(DEFAULT_IMG)
            self._update_view()
        except Exception as exc:
            messagebox.showerror("Erreur de chargement", str(exc))

    def _choose_image(self):
        path = filedialog.askopenfilename(
            title="Choisir une image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not path:
            return
        try:
            self.img_bgr = load_image_safe(path)
            self._update_view()
        except Exception as exc:
            messagebox.showerror("Erreur de chargement", f"Impossible de lire cette image :\n{exc}")

    def _show_bgr(self, bgr_img):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        max_w, max_h = 880, 620
        pil_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil_img)
        self.photo_refs["main"] = tk_img
        self.img_label.configure(image=tk_img)

    def _update_view(self):
        if self.img_bgr is None:
            return
        try:
            gray = cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2GRAY)
            mode = self.mode_var.get()
            nfeat = int(self.nfeatures.get())

            if mode == "Détection Harris vs ORB":
                t0 = time.perf_counter()
                dst = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=float(self.harris_k.get()))
                dst_d = cv2.dilate(dst, None)
                max_val = float(dst_d.max()) if dst_d.size > 0 else 0.0
                if max_val > 0:
                    mask = dst_d > (float(self.harris_thresh.get()) / 100.0) * max_val
                else:
                    mask = np.zeros_like(gray, dtype=bool)
                t_harris = (time.perf_counter() - t0) * 1000.0
                vis_h = self.img_bgr.copy()
                vis_h[mask] = [0, 0, 255]

                t0 = time.perf_counter()
                orb = cv2.ORB_create(nfeatures=nfeat)
                kp_o, _ = orb.detectAndCompute(gray, None)
                t_orb = (time.perf_counter() - t0) * 1000.0
                vis_o = cv2.drawKeypoints(
                    self.img_bgr, kp_o, None, color=(0, 200, 80), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
                )

                combined = np.hstack([vis_h, vis_o])
                self._show_bgr(combined)
                self.title_out.configure(text="Gauche : Détecteur de Harris (rouge)  |  Droite : Détecteur ORB (vert)")
                self.info_label.configure(
                    text=(
                        f"Dimensions : {self.img_bgr.shape[1]}x{self.img_bgr.shape[0]}\n"
                        f"Harris : {int(np.sum(mask))} pixels\n"
                        f"Temps Harris : {t_harris:.1f} ms\n\n"
                        f"ORB : {len(kp_o)} points clés\n"
                        f"Temps ORB : {t_orb:.1f} ms"
                    )
                )
            else:
                ang = float(self.angle.get())
                sc = float(self.scale.get())
                ratio = float(self.lowe_ratio.get())
                h, w = self.img_bgr.shape[:2]
                M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, sc)
                img_t = cv2.warpAffine(self.img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                gray_t = cv2.cvtColor(img_t, cv2.COLOR_BGR2GRAY)

                t0 = time.perf_counter()
                if mode == "Appariement SIFT":
                    det = cv2.SIFT_create(nfeatures=nfeat)
                    norm = cv2.NORM_L2
                else:
                    det = cv2.ORB_create(nfeatures=nfeat)
                    norm = cv2.NORM_HAMMING

                kp1, des1 = det.detectAndCompute(gray, None)
                kp2, des2 = det.detectAndCompute(gray_t, None)
                good = []
                if des1 is not None and des2 is not None and len(kp1) >= 2 and len(kp2) >= 2:
                    bf = cv2.BFMatcher(norm)
                    for pair in bf.knnMatch(des1, des2, k=2):
                        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                            good.append(pair[0])
                elapsed = (time.perf_counter() - t0) * 1000.0

                vis = cv2.drawMatches(
                    self.img_bgr,
                    kp1,
                    img_t,
                    kp2,
                    sorted(good, key=lambda x: x.distance)[:50],
                    None,
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
                )
                self._show_bgr(vis)
                self.title_out.configure(
                    text=f"{mode} — Rotation {ang:.0f}°, Échelle {sc:.1f}x, Ratio {ratio:.2f} (top 50 affichés)"
                )
                self.info_label.configure(
                    text=(
                        f"Dimensions : {w}x{h}\n"
                        f"Points img 1 : {len(kp1)}\n"
                        f"Points img 2 : {len(kp2)}\n"
                        f"Bons appariements : {len(good)}\n"
                        f"Temps total : {elapsed:.1f} ms"
                    )
                )
        except Exception as exc:
            messagebox.showerror("Erreur de traitement", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    app = PointsInteretApp(root)
    root.mainloop()