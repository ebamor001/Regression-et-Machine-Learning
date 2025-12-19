###############################################################################
# MODULES
###############################################################################
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

###############################################################################
# LOAD MNIST
###############################################################################
mnist = fetch_openml(data_id=554, parser='auto')

data = mnist.data
img = data.to_numpy()                         # (70000, 784)
lb  = np.array(mnist.target, dtype=int)       #les labels

X_train, X_test, y_train, y_test = train_test_split(
    img, lb,
    test_size=0.25,
    random_state=0,
    stratify=lb
)

k = len(np.unique(lb))
(n, p) = img.shape
n_train = y_train.size
n_test  = y_test.size

print("Shape images =", img.shape)
print("Shape labels =", lb.shape)
print("n_train =", n_train, "| n_test =", n_test)

###############################################################################
# DISPLAY A SAMPLE : affichage des 16 premières images sous forme de grille 4×4
###############################################################################
m = 16
plt.figure(figsize=(4, 4))
for i in range(m):
    ex_plot = plt.subplot(int(np.sqrt(m)), int(np.sqrt(m)), i + 1)
    #on repasse du vecteur 784 à l’image 2D
    plt.imshow(img[i, :].reshape((28, 28)), cmap='gray')
    ex_plot.set_xticks(())
    ex_plot.set_yticks(())
plt.tight_layout()
plt.savefig("mnist_samples.png", dpi=200)
plt.close() 

###############################################################################
# 1) STANDARDISATION
###############################################################################
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

classes = np.unique(lb)

###############################################################################
# 2) RÉGRESSION LOGISTIQUE L2
###############################################################################
log_l2 = LogisticRegression(
    penalty="l2",
    C=1.0,
    solver="lbfgs",
    multi_class="multinomial",
    max_iter=2000,
    n_jobs=1
)

print("\n=== Entraînement logistique L2 ===")
log_l2.fit(X_train_sc, y_train)
y_pred_l2 = log_l2.predict(X_test_sc)

acc_l2 = accuracy_score(y_test, y_pred_l2)
print("Accuracy test (L2) =", acc_l2)

# Matrice de confusion L2
cm_l2 = confusion_matrix(y_test, y_pred_l2, labels=classes)
disp_l2 = ConfusionMatrixDisplay(confusion_matrix=cm_l2,
                                 display_labels=classes)

plt.figure(figsize=(8, 8))
disp_l2.plot(cmap="Blues", values_format="d")
plt.title("Matrice de confusion - Régression logistique L2")
plt.tight_layout()
plt.savefig("mnist_confusion_l2.png", dpi=200)
plt.close()

# Coefficients L2 en images
W_l2 = log_l2.coef_                 # (10, 784) une ligne par classe (0,…,9)
vmax_l2 = np.max(np.abs(W_l2))
 
plt.figure(figsize=(10, 4))
for i, c in enumerate(classes):
    ax = plt.subplot(2, 5, i + 1)
    ax.imshow(W_l2[i].reshape(28, 28),
              cmap="RdBu",  #rouge = poids positifs, bleu = poids négatifs, blanc ≈ 0.
              vmin=-vmax_l2  , #centré  
              vmax=vmax_l2)
    ax.set_title(f"Classe {c}")
    ax.set_xticks([])
    ax.set_yticks([])
plt.suptitle("Poids logistique - régularisation L2")
plt.tight_layout()
plt.savefig("mnist_weights_l2.png", dpi=200)
plt.close()

###############################################################################
# 3) RÉGRESSION LOGISTIQUE L1
###############################################################################
# on réduit la taille d'apprentissage pour que ça tourne vite
max_l1_train = 10000
if X_train_sc.shape[0] > max_l1_train:
    rng = np.random.default_rng(0)
    idx = rng.choice(X_train_sc.shape[0], size=max_l1_train, replace=False)
    X_train_sc_l1 = X_train_sc[idx]
    y_train_l1    = y_train[idx]
else:
    X_train_sc_l1 = X_train_sc
    y_train_l1    = y_train

print("\nTaille utilisée pour L1 :", X_train_sc_l1.shape[0])

log_l1 = LogisticRegression(
    penalty="l1",
    C=0.5,                 # un peu plus régularisé -> plus de zéros
    solver="saga",
    multi_class="ovr",     # plus léger que multinomial pour L1
    max_iter=500,
    n_jobs=1
)

print("\n=== Entraînement logistique L1 (saga) ===")
log_l1.fit(X_train_sc_l1, y_train_l1)
y_pred_l1 = log_l1.predict(X_test_sc)

acc_l1 = accuracy_score(y_test, y_pred_l1)
print("Accuracy test (L1) =", acc_l1)

# Matrice de confusion L1
cm_l1 = confusion_matrix(y_test, y_pred_l1, labels=classes)
disp_l1 = ConfusionMatrixDisplay(confusion_matrix=cm_l1,
                                 display_labels=classes)

plt.figure(figsize=(8, 8))
disp_l1.plot(cmap="Blues", values_format="d")
plt.title("Matrice de confusion - Régression logistique L1")
plt.tight_layout()
plt.savefig("mnist_confusion_l1.png", dpi=200)
plt.close()

# Coefficients L1 en images
W_l1 = log_l1.coef_
vmax_l1 = np.max(np.abs(W_l1))

plt.figure(figsize=(10, 4))
for i, c in enumerate(classes):
    ax = plt.subplot(2, 5, i + 1)
    ax.imshow(W_l1[i].reshape(28, 28),
              cmap="RdBu",
              vmin=-vmax_l1,
              vmax=vmax_l1)
    ax.set_title(f"Classe {c}")
    ax.set_xticks([])
    ax.set_yticks([])
plt.suptitle("Poids logistique - régularisation L1")
plt.tight_layout()
plt.savefig("mnist_weights_l1.png", dpi=200)
plt.close()

###############################################################################
# 4) PARCIMONIE L1
###############################################################################
zero_ratio = np.mean(W_l1 == 0)
print("\nProportion de coefficients exactement nuls (L1) =", zero_ratio)
