# TP 1 - Les differents types d'images
# Reconnaissance des formes - M1

import cv2
import numpy as np
import matplotlib.pyplot as plt


def charger_image(chemin):
    # OpenCV ouvre les couleurs en BGR, matplotlib les attend en RGB
    image = cv2.imread(chemin)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def convertir_en_gris(image):
    # Un seul canal : 256 niveaux de gris, donc 8 bits
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def convertir_en_binaire(image_grise, seuil):
    # Plus clair que le seuil = blanc (255), sinon noir (0)
    valeur, image_binaire = cv2.threshold(image_grise, seuil, 255, cv2.THRESH_BINARY)
    return image_binaire


def garder_canal(image, numero):
    # On met les deux autres canaux a zero : 0 = R, 1 = G, 2 = B
    resultat = np.zeros_like(image)
    resultat[:, :, numero] = image[:, :, numero]
    return resultat



# ---------- programme principal ----------

image = charger_image("astronaute.jpg")
image_grise = convertir_en_gris(image)
image_binaire = convertir_en_binaire(image_grise, 100)   # seuil choisi : 100

images = [image,
          image_grise,
          image_binaire,
          garder_canal(image, 0),
          garder_canal(image, 1),
          garder_canal(image, 2)]

titres = ["Couleur : 3 x 8 bits", "Gris : 8 bits", "Binaire : 1 bit",
          "Canal R", "Canal G", "Canal B"]

# Une figure de 1 ligne et 6 colonnes
figure, grille = plt.subplots(1, 6, figsize=(18, 4))

for i in range(6):
    if i == 1 or i == 2:
        grille[i].imshow(images[i], cmap="gray", vmin=0, vmax=255)  # images a 1 canal
    else:
        grille[i].imshow(images[i])                                 # images en couleur
    grille[i].set_title(titres[i])
    grille[i].axis("off")

plt.tight_layout()
plt.savefig("resultat_exercice2.png", dpi=100)
plt.show()
