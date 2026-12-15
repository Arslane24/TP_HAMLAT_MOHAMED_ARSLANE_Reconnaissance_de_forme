# TP 1 - Transformations geometriques d'une image
# Reconnaissance des formes - M1

import cv2
import numpy as np
import matplotlib.pyplot as plt


def charger_image(chemin):
    # On ouvre l'image en niveaux de gris et on la met en 512x512
    image = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(image, (512, 512))


def translater(image, dx, dy):
    # dx = deplacement vers la droite, dy = deplacement vers le bas
    hauteur, largeur = image.shape
    matrice = np.float32([[1, 0, dx],
                          [0, 1, dy]])
    return cv2.warpAffine(image, matrice, (largeur, hauteur))


def tourner(image, angle):
    # Rotation autour du centre de l'image
    hauteur, largeur = image.shape
    centre = (largeur // 2, hauteur // 2)
    matrice = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(image, matrice, (largeur, hauteur))


def reduire(image, taille):
    # Reduction a taille x taille pixels
    return cv2.resize(image, (taille, taille), interpolation=cv2.INTER_AREA)


# ---------- programme principal ----------

image = charger_image("Cameraman.jpg")

images = [image,
          translater(image, 80, 40),
          tourner(image, 30),
          reduire(image, 128)]

titres = ["Originale 512x512",
          "Translation (80, 40)",
          "Rotation 30 degres",
          "Reduite x0,25 (128x128)"]

# Une figure de 1 ligne et 4 colonnes
figure, grille = plt.subplots(1, 4, figsize=(14, 4))

for i in range(4):
    grille[i].imshow(images[i], cmap="gray", vmin=0, vmax=255)
    grille[i].set_title(titres[i])
    grille[i].axis("off")

plt.tight_layout()
plt.savefig("resultat_exercice5.png", dpi=100)
plt.show()


# ---------- REMARQUES ----------
#
# Translation et rotation gardent une image de 512x512 : les pixels
# qui sortent du cadre sont perdus, et les zones vides laissees
# derriere sont remplies en noir.
#
# La rotation fait apparaitre quatre coins noirs, car un carre
# tourne ne rentre plus dans un carre de meme taille.
#
# La reduction, elle, change vraiment la taille du tableau :
# 128x128 au lieu de 512x512, soit 16 fois moins de pixels.
