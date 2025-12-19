import numpy as np
import matplotlib.pyplot as plt

def mse(y, y_pred):
    return np.mean((y - y_pred)**2)

def ols_fit_affine(x, y):
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    beta = np.linalg.inv(X.T @ X) @ (X.T @ y)
    return beta  # [beta0, beta1]

def ridge_fit_affine(x, y, lam):
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    I = np.eye(2)  # on régularise beta0 et beta1 comme dans l'énoncé (p=1)
    beta = np.linalg.inv(X.T @ X + n * lam * I) @ (X.T @ y)
    return beta

# ----------------------------
# Chargement data3 (format 2,n)
# ----------------------------
data3 = np.load("data3.npy")
x = data3[0, :]
y = data3[1, :]

# ----------------------------
# OLS
# ----------------------------
beta_ols = ols_fit_affine(x, y)
y_ols = beta_ols[0] + beta_ols[1] * x
R_ols = mse(y, y_ols)

print("=== OLS data3 ===")
print("beta0 =", beta_ols[0])
print("beta1 =", beta_ols[1])
print("R_ols =", R_ols)

# ----------------------------
# Ridge : tester plusieurs lambda
# ----------------------------
lambdas = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
results = []

print("\n=== Ridge data3 ===")
for lam in lambdas:
    if lam == 0.0:
        beta = beta_ols
    else:
        beta = ridge_fit_affine(x, y, lam)

    y_pred = beta[0] + beta[1] * x
    R = mse(y, y_pred)
    results.append((lam, beta[0], beta[1], R))
    print(f"lambda={lam:>6} -> beta0={beta[0]: .4f}, beta1={beta[1]: .4f}, R={R: .4f}")

# ----------------------------
# Plot comparatif des droites
# ----------------------------
plt.figure()
plt.scatter(x, y, s=20, label="données")

x_plot = np.linspace(x.min(), x.max(), 200)

# OLS line
y_plot = beta_ols[0] + beta_ols[1] * x_plot
plt.plot(x_plot, y_plot, label="OLS")

# Quelques ridge visibles
for lam in [1e-2, 1e-1, 1.0]:
    beta = ridge_fit_affine(x, y, lam)
    y_plot = beta[0] + beta[1] * x_plot
    plt.plot(x_plot, y_plot, label=f"Ridge λ={lam}")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Comparaison OLS vs Ridge (modèle affine) sur data3")
plt.legend()
plt.tight_layout()
plt.savefig("data3_ols_vs_ridge.png", dpi=200)
plt.show()
