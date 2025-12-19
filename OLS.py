import numpy as np
import matplotlib.pyplot as plt

def ols_1d(x, y):
    """
    OLS pour y ≈ beta0 + beta1 x
    Retourne beta0, beta1
    """
    n = len(x)

    # X = [1, x]
    X = np.column_stack((np.ones(n), x))

    # Solution OLS : beta = (X^T X)^(-1) X^T y
    beta = np.linalg.inv(X.T @ X) @ (X.T @ y)

    beta0, beta1 = beta[0], beta[1]
    return beta0, beta1

def run(file_name):
    data = np.load(file_name)
    
    x = data[0, :]
    y = data[1, :]

    beta0, beta1 = ols_1d(x, y)

    # Prédictions sur les points d'entraînement
    y_pred = beta0 + beta1 * x
    R = np.mean((y - y_pred)**2)

    # Plot
    plt.figure()
    plt.scatter(x, y, label="données")

    x_plot = np.linspace(x.min(), x.max(), 200)
    y_plot = beta0 + beta1 * x_plot
    plt.plot(x_plot, y_plot, label="OLS")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"OLS sur {file_name}")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"=== {file_name} ===")
    print("beta0 =", beta0)
    print("beta1 =", beta1)
    print("Erreur d'apprentissage R =", R)
    print()

# Lancer sur les deux jeux
run("data1.npy")
run("data2.npy")
