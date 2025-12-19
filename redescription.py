import numpy as np
import matplotlib.pyplot as plt

def poly_design(x, degree):
    # Phi = [1, x, x^2, ..., x^degree]
    return np.column_stack([x**k for k in range(degree + 1)])

def ols_fit(Phi, y):
    # beta = (Phi^T Phi)^(-1) Phi^T y
    beta = np.linalg.inv(Phi.T @ Phi) @ (Phi.T @ y)
    return beta

def mse(y, y_pred):
    return np.mean((y - y_pred)**2)

def plot_poly(x, y, beta, degree, title, save_name):
    plt.figure()
    plt.scatter(x, y, label="données", s=15)

    x_plot = np.linspace(x.min(), x.max(), 500)
    Phi_plot = poly_design(x_plot, degree)
    y_plot = Phi_plot @ beta

    plt.plot(x_plot, y_plot, label=f"Poly degré {degree}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_name, dpi=200)
    plt.show()

# ----------------------------
# Q4 : data2 polynomial 
# ----------------------------
data2 = np.load("data2.npy")
x2 = data2[0, :]
y2 = data2[1, :]

degrees = range(1, 11)
errors = []

print("=== Recherche du degré pour data2 ===")
for q in degrees:
    Phi = poly_design(x2, q)
    beta = ols_fit(Phi, y2)
    y_pred = Phi @ beta
    R = mse(y2, y_pred)
    errors.append(R)
    print(f"degré {q} -> R = {R}")

best_q = degrees[int(np.argmin(errors))]
print("\nMeilleur degré (sur apprentissage) =", best_q)

Phi2 = poly_design(x2, best_q)
beta2 = ols_fit(Phi2, y2)
y2_pred = Phi2 @ beta2
R2_poly = mse(y2, y2_pred)

print("\n=== data2 polynomial ===")
print("degré q =", best_q)
print("R_poly =", R2_poly)

plot_poly(
    x2, y2, beta2, best_q,
    title="Régression polynomiale OLS sur data2.npy",
    save_name="data2_poly.png"
)

# ----------------------------
# Q5 : data3 polynomial degré 10
# ----------------------------
data3 = np.load("data3.npy")
x3 = data3[0, :]
y3 = data3[1, :]

q = 10
Phi3 = poly_design(x3, q)
beta3 = ols_fit(Phi3, y3)
y3_pred = Phi3 @ beta3
R3_poly10 = mse(y3, y3_pred)

print("\n=== data3 polynomial degré 10 ===")
print("R_poly10 =", R3_poly10)

plot_poly(
    x3, y3, beta3, q,
    title="Régression polynomiale OLS degré 10 sur data3.npy",
    save_name="data3_poly10.png"
)
