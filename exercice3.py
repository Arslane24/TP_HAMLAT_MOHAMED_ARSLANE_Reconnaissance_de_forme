# TP 1 - Le canal alpha (RGBA)
# Reconnaissance des formes - M1

import cv2
import numpy as np
import matplotlib.pyplot as plt


def charger_image(chemin):
    # OpenCV ouvre les couleurs en BGR, matplotlib les attend en RGB
    image = cv2.imread(chemin)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def creer_canal_alpha(hauteur, largeur):
    # Degrade de 0 a gauche (transparent) vers 255 a droite (opaque)
    ligne = np.linspace(0, 255, largeur)      # une ligne de 0 a 255
    alpha = np.tile(ligne, (hauteur, 1))      # on recopie cette ligne partout
    return alpha.astype(np.uint8)


def composer_sur_fond(image, alpha, couleur_fond):
    # Melange pixel par pixel : alpha fort -> image, alpha faible -> fond
    poids = alpha.astype(float) / 255               # on ramene alpha entre 0 et 1
    poids = cv2.merge([poids, poids, poids])        # le meme poids pour R, G et B
    fond = np.zeros_like(image)
    fond[:, :] = couleur_fond
    resultat = image * poids + fond * (1 - poids)
    return resultat.astype(np.uint8)


# ---------- programme principal ----------

image = charger_image("astronaute.jpg")
hauteur, largeur, nb_canaux = image.shape

# 1) et 2) on fabrique le canal alpha, absent du fichier JPEG
alpha = creer_canal_alpha(hauteur, largeur)

# 3) on assemble les 4 canaux pour obtenir une image RGBA
rouge, vert, bleu = cv2.split(image)
image_rgba = cv2.merge([rouge, vert, bleu, alpha])
print("Image RGB  :", image.shape)
print("Image RGBA :", image_rgba.shape)

# 4) on compose l'image sur un fond vert pour voir la transparence
image_composee = composer_sur_fond(image, alpha, (60, 140, 90))

figure, grille = plt.subplots(1, 2, figsize=(11, 5))

grille[0].imshow(image_composee)
grille[0].set_title("Image RGBA composee sur fond vert")
grille[0].axis("off")

# 5) on affiche le canal alpha tout seul, en niveaux de gris
grille[1].imshow(alpha, cmap="gray", vmin=0, vmax=255)
grille[1].set_title("Canal alpha : 0 = transparent, 255 = opaque")
grille[1].axis("off")

plt.tight_layout()
plt.savefig("resultat_exercice3.png", dpi=100)
plt.show()


# ---------- REPONSE A LA QUESTION ----------
#
# Le canal alpha dit, pour chaque pixel, s'il laisse voir le fond.
# alpha = 0   : pixel transparent, on ne voit que le fond.
# alpha = 255 : pixel opaque, on ne voit que l'image.
#
# Ici l'alpha augmente de gauche a droite : l'image se devoile
# progressivement. A gauche elle est noyee dans le vert du fond,
# a droite elle apparait normalement.
#
# L'alpha ne change pas les couleurs de l'image : il change
# seulement leur melange avec le fond.
