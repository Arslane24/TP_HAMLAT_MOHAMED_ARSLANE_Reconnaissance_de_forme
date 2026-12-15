# TP 1 - Echantillonnage et quantification d'une image
# Reconnaissance des formes - M1

import cv2
import numpy as np
import matplotlib.pyplot as plt


def charger_image(chemin):
    # On ouvre l'image en niveaux de gris et on la met en 512x512
    image = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_NEAREST)
    return image


def echantillonner(image, taille):
    # On reduit l'image, puis on la reagrandit a 512x512
    # INTER_NEAREST recopie le pixel voisin : on voit bien les gros carres
    petite = cv2.resize(image, (taille, taille), interpolation=cv2.INTER_NEAREST)
    grande = cv2.resize(petite, (512, 512), interpolation=cv2.INTER_NEAREST)
    return grande


def quantifier(image, nb_niveaux):
    # On garde seulement nb_niveaux niveaux de gris au lieu de 256
    pas = 256 // nb_niveaux
    resultat = (image // pas) * pas                      # on regroupe les gris proches
    resultat = resultat.astype(float) * 255 / (256 - pas)  # on etale sur 0..255
    return resultat.astype(np.uint8)

# ---------- programme principal ----------

image = charger_image("Cameraman.jpg")

tailles = [512, 128, 32, 16]
niveaux = [256, 16, 4, 2]
bits = [8, 4, 2, 1]

# Une figure de 2 lignes et 4 colonnes
figure, grille = plt.subplots(2, 4, figsize=(14, 7))

# Ligne 1 : echantillonnage
for i in range(4):
    resultat = echantillonner(image, tailles[i])
    grille[0][i].imshow(resultat, cmap="gray", vmin=0, vmax=255)
    grille[0][i].set_title(str(tailles[i]) + "x" + str(tailles[i]) + " pixels")
    grille[0][i].axis("off")

# Ligne 2 : quantification
for i in range(4):
    resultat = quantifier(image, niveaux[i])
    grille[1][i].imshow(resultat, cmap="gray", vmin=0, vmax=255)
    grille[1][i].set_title(str(niveaux[i]) + " niveaux (" + str(bits[i]) + " bits)")
    grille[1][i].axis("off")

# Etiquettes des deux lignes
figure.text(0.02, 0.75, "Echantillonnage", rotation=90)
figure.text(0.02, 0.27, "Quantification", rotation=90)

plt.tight_layout(rect=[0.04, 0, 1, 1])
plt.savefig("resultat_exercice1.png", dpi=100)
plt.show()


# ---------- REPONSE A LA QUESTION ----------
#
# Moins de pixels (echantillonnage) :
# l'image devient carrelee, on ne voit plus les details.
# A 16x16 on ne reconnait plus rien.
#
# Moins de niveaux de gris (quantification) :
# l'image reste nette, mais les gris se cassent en aplats.
# A 2 niveaux il ne reste qu'une silhouette noir et blanc.
#
# Difference :
# l'echantillonnage casse la forme et garde les nuances,
# la quantification garde la forme et casse les nuances.
