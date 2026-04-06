# ============================================================
#   TP : Classification du cancer du sein avec un MLP
#   Implémentation manuelle (sans sklearn pour le modèle)
# ============================================================

import numpy as np
from sklearn.datasets import load_breast_cancer   # autorisé uniquement pour charger les données


# ─────────────────────────────────────────────
# PARTIE 1 : Chargement des données
# ─────────────────────────────────────────────

data = load_breast_cancer()

X = data.data    # shape (569, 30) — variables d'entrée
y = data.target  # labels originaux : 1 = bénin, 0 = malin (convention sklearn)

# Inverser les labels pour respecter la consigne :
#   1 → malin  |  0 → bénin
y = 1 - y  # simple inversion : bénin(1→0), malin(0→1)

print("─── Partie 1 : Données chargées ───")
print(f"  Taille de X : {X.shape}")
print(f"  Taille de y : {y.shape}")
print(f"  Malins  (y=1) : {y.sum()}")
print(f"  Bénins  (y=0) : {(1-y).sum()}\n")


# ─────────────────────────────────────────────
# PARTIE 2 : Prétraitement
# ─────────────────────────────────────────────

# 2-a) Sélectionner seulement les 5 premières features
X = X[:, :5]   # shape → (569, 5)

# 2-b) Normalisation Min-Max : X_norm = (X - X_min) / (X_max - X_min)
#      On calcule min/max sur l'ensemble du dataset (colonne par colonne)
X_min = X.min(axis=0)   # vecteur (5,)
X_max = X.max(axis=0)   # vecteur (5,)
X = (X - X_min) / (X_max - X_min)   # toutes les valeurs sont maintenant dans [0, 1]

# Reformater y en colonne pour faciliter les calculs matriciels : shape (569, 1)
y = y.reshape(-1, 1)

print("─── Partie 2 : Prétraitement ───")
print(f"  X normalisé — min : {X.min():.4f}  max : {X.max():.4f}")
print(f"  Shape final de X  : {X.shape}\n")


# ─────────────────────────────────────────────
# PARTIE 3 : Architecture & Initialisation
# ─────────────────────────────────────────────
#
#   Couche d'entrée  : 5 neurones  (une par feature)
#   Couche cachée    : 4 neurones
#   Couche de sortie : 1 neurone   (probabilité d'être malin)

np.random.seed(42)   # reproductibilité

n_input  = 5   # nombre de features d'entrée
n_hidden = 4   # taille de la couche cachée
n_output = 1   # un seul neurone de sortie (classification binaire)

# Poids de la couche cachée  : shape (n_input, n_hidden)
W1 = np.random.randn(n_input, n_hidden) * 0.01

# Biais de la couche cachée  : shape (1, n_hidden)
b1 = np.zeros((1, n_hidden))

# Poids de la couche de sortie : shape (n_hidden, n_output)
W2 = np.random.randn(n_hidden, n_output) * 0.01

# Biais de la couche de sortie : shape (1, n_output)
b2 = np.zeros((1, n_output))

print("─── Partie 3 : Architecture ───")
print(f"  W1 : {W1.shape}  b1 : {b1.shape}")
print(f"  W2 : {W2.shape}  b2 : {b2.shape}\n")


# ─────────────────────────────────────────────
# PARTIE 4 : Propagation avant (Forward Pass)
# ─────────────────────────────────────────────

def sigmoid(z):
    """Fonction d'activation sigmoïde : σ(z) = 1 / (1 + e^(-z))
    Retourne une valeur entre 0 et 1, idéale pour la classification binaire."""
    return 1 / (1 + np.exp(-z))


def forward(X, W1, b1, W2, b2):
    """
    Propagation avant complète.
    
    Étapes :
      1. Z1  = X · W1 + b1         (combinaison linéaire couche cachée)
      2. A1  = sigmoid(Z1)         (activation couche cachée)
      3. Z2  = A1 · W2 + b2        (combinaison linéaire couche sortie)
      4. A2  = sigmoid(Z2)         (activation couche sortie → probabilité)
    
    Retourne Z1, A1, Z2, A2 (nécessaires pour la rétropropagation).
    """
    Z1 = X.dot(W1) + b1      # shape (m, 4)
    A1 = sigmoid(Z1)         # shape (m, 4)

    Z2 = A1.dot(W2) + b2     # shape (m, 1)
    A2 = sigmoid(Z2)         # shape (m, 1) — sortie finale (probabilités)

    return Z1, A1, Z2, A2


# ─────────────────────────────────────────────
# PARTIE 5 : Fonction de coût — MSE
# ─────────────────────────────────────────────

def mse(y_true, y_pred):
    """
    Erreur Quadratique Moyenne (Mean Squared Error).
    MSE = (1/m) * Σ (y_pred - y_true)²
    
    m : nombre d'exemples
    Plus MSE est faible, meilleur est le modèle.
    """
    m = y_true.shape[0]
    return (1 / m) * np.sum((y_pred - y_true) ** 2)


# ─────────────────────────────────────────────
# PARTIE 6 : Rétropropagation (Backpropagation)
# ─────────────────────────────────────────────

def sigmoid_derivative(a):
    """
    Dérivée de la sigmoïde en fonction de sa propre sortie a = σ(z).
    σ'(z) = σ(z) · (1 − σ(z))  =  a · (1 − a)
    Utilisée pour calculer les gradients lors de la rétropropagation.
    """
    return a * (1 - a)


def backward(X, y, A1, A2, W2):
    """
    Rétropropagation du gradient à travers le réseau.
    
    Calcul des gradients de la MSE par rapport à chaque paramètre :
    
    ∂L/∂A2  → erreur en sortie
    ∂L/∂W2  → gradient des poids de la couche de sortie
    ∂L/∂b2  → gradient du biais de la couche de sortie
    ∂L/∂A1  → propagation de l'erreur vers la couche cachée
    ∂L/∂W1  → gradient des poids de la couche cachée
    ∂L/∂b1  → gradient du biais de la couche cachée
    """
    m = X.shape[0]  # nombre d'exemples

    # ── Couche de sortie ──────────────────────────────────────────
    # Erreur en sortie : dérivée de MSE × dérivée de sigmoid
    dA2 = (2 / m) * (A2 - y)                  # ∂MSE/∂A2
    dZ2 = dA2 * sigmoid_derivative(A2)        # ∂MSE/∂Z2

    dW2 = A1.T.dot(dZ2)                        # gradient de W2
    db2 = np.sum(dZ2, axis=0, keepdims=True)   # gradient de b2

    # ── Couche cachée ─────────────────────────────────────────────
    # Propager l'erreur en remontant à travers W2
    dA1 = dZ2.dot(W2.T)                        # ∂MSE/∂A1
    dZ1 = dA1 * sigmoid_derivative(A1)        # ∂MSE/∂Z1

    dW1 = X.T.dot(dZ1)                         # gradient de W1
    db1 = np.sum(dZ1, axis=0, keepdims=True)   # gradient de b1

    return dW1, db1, dW2, db2


# ─────────────────────────────────────────────
# PARTIE 7 : Mise à jour des poids (Gradient Descent)
# ─────────────────────────────────────────────

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, lr):
    """
    Descente de gradient : mise à jour des paramètres.
    
    Règle de mise à jour : θ ← θ - η · ∂L/∂θ
    
    η (lr) : taux d'apprentissage — contrôle la taille du pas.
    Un lr trop grand → instabilité ; trop petit → convergence lente.
    """
    W1 = W1 - lr * dW1
    b1 = b1 - lr * db1
    W2 = W2 - lr * dW2
    b2 = b2 - lr * db2
    return W1, b1, W2, b2


# ─────────────────────────────────────────────
# PARTIE 8 : Boucle d'apprentissage
# ─────────────────────────────────────────────

epochs = 10000   # nombre d'itérations d'entraînement
lr     = 1.0     # taux d'apprentissage η  (plus grand → convergence plus rapide)

print("─── Partie 8 : Entraînement ───")
print(f"  Epochs : {epochs}  |  lr : {lr}\n")

for epoch in range(1, epochs + 1):

    # 1. Propagation avant
    Z1, A1, Z2, A2 = forward(X, W1, b1, W2, b2)

    # 2. Calcul du coût (MSE)
    loss = mse(y, A2)

    # 3. Rétropropagation
    dW1, db1, dW2, db2 = backward(X, y, A1, A2, W2)

    # 4. Mise à jour des paramètres
    W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, lr)

    # Afficher la perte toutes les 500 itérations
    if epoch % 500 == 0:
        print(f"  Epoch {epoch:5d} / {epochs}  —  MSE : {loss:.6f}")


# ─────────────────────────────────────────────
# PARTIE 9 : Évaluation
# ─────────────────────────────────────────────

# Propagation finale pour obtenir les prédictions sur l'ensemble du dataset
_, _, _, A2_final = forward(X, W1, b1, W2, b2)

# Règle de décision :
#   sortie ≥ 0.5  →  malin  (1)
#   sortie <  0.5 →  bénin  (0)
y_pred = (A2_final >= 0.5).astype(int)

# Accuracy = (nombre de prédictions correctes) / (nombre total d'exemples)
accuracy = np.mean(y_pred == y) * 100

print("\n─── Partie 9 : Évaluation ───")
print(f"  Accuracy : {accuracy:.2f} %")
print(f"  Prédictions correctes : {int(np.sum(y_pred == y))} / {len(y)}")