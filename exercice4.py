# TP 1 - Influence du contraste sur l'image et son histogramme
# Reconnaissance des formes - M1

import cv2
import numpy as np
import matplotlib.pyplot as plt


def charger_image(chemin):
    # On ouvre l'image en niveaux de gris
    return cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)


def transformer(image, alpha, beta):
    # alpha ecrase ou etire les gris, beta deplace toute l'image
    # nouveau_pixel = alpha * ancien_pixel + beta
    resultat = image.astype(float) * alpha + beta
    resultat = np.clip(resultat, 0, 255)   # on reste entre 0 et 255
    return resultat.astype(np.uint8)


def calculer_histogramme(image):
    # Compte combien de pixels ont chaque niveau de gris de 0 a 255
    histogramme = cv2.calcHist([image], [0], None, [256], [0, 256])
    return histogramme.flatten()


# ---------- programme principal ----------

image = charger_image("Cameraman.jpg")

sombre = transformer(image, 0.5, 0)      # on divise les gris par 2
claire = transformer(image, 0.5, 128)    # on divise par 2 puis on remonte
faible = transformer(image, 0.3, 90)     # on ecrase les gris autour de 128

images = [image, sombre, claire, faible]
titres = ["Bien contrastee", "Sombre", "Claire", "Faible contraste"]
couleurs = ["#3a3f52", "#3a3f52", "#e8b04b", "#4a9d93"]

figure, grille = plt.subplots(2, 4, figsize=(14, 6))

for i in range(4):
    # Ligne 1 : les images
    grille[0][i].imshow(images[i], cmap="gray", vmin=0, vmax=255)
    grille[0][i].set_title(titres[i])
    grille[0][i].axis("off")

    # Ligne 2 : les histogrammes
    histogramme = calculer_histogramme(images[i])
    grille[1][i].fill_between(range(256), histogramme, color=couleurs[i])
    grille[1][i].set_xlim(0, 255)
    grille[1][i].set_xticks([0, 128, 255])
    grille[1][i].set_yticks([])

plt.tight_layout()
plt.savefig("resultat_exercice4.png", dpi=100)
plt.show()


# ---------- REPONSE A LA QUESTION ----------
#
# Image sombre : les niveaux se concentrent a gauche, entre 0 et 128.
# Image claire : les niveaux se concentrent a droite, entre 128 et 255.
# L'histogramme garde la meme forme, il est seulement deplace.
#
# Bien contrastee : l'histogramme occupe toute la largeur, du noir
# jusqu'au blanc. Il y a des pixels tres sombres et tres clairs.
#
# Faible contraste : l'histogramme est tasse sur une petite zone au
# milieu. Il ne reste ni vrai noir ni vrai blanc, l'image parait grise
# et delavee.
#
# En resume : la position de l'histogramme donne la luminosite,
# sa largeur donne le contraste.
