import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso

def mse(y, y_pred):
    return np.mean((y - y_pred)**2)

# ----------------------------
# Chargement data3 (format 2,n)
# ----------------------------
data3 = np.load("data3.npy")
x = data3[0, :]
y = data3[1, :]

X = x.reshape(-1, 1)

# ----------------------------
# OLS
# ----------------------------
ols = LinearRegression(fit_intercept=True)
ols.fit(X, y)
y_ols = ols.predict(X)
R_ols = mse(y, y_ols)

print("=== OLS ===")
print("beta0 =", ols.intercept_)
print("beta1 =", ols.coef_[0])
print("R_ols =", R_ols)

# ----------------------------
# Ridge & Lasso
# ----------------------------
lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

ridge_results = []
lasso_results = []

print("\n=== Ridge vs Lasso ===")
for lam in lambdas:
    ridge = Ridge(alpha=lam, fit_intercept=True)
    ridge.fit(X, y)
    y_r = ridge.predict(X)
    R_r = mse(y, y_r)
    ridge_results.append((lam, ridge.intercept_, ridge.coef_[0], R_r))

    lasso = Lasso(alpha=lam, fit_intercept=True, max_iter=10000)
    lasso.fit(X, y)
    y_l = lasso.predict(X)
    R_l = mse(y, y_l)
    lasso_results.append((lam, lasso.intercept_, lasso.coef_[0], R_l))

    print(f"lambda={lam:>6} | Ridge beta1={ridge.coef_[0]: .4f}, R={R_r: .4f} "
          f"| Lasso beta1={lasso.coef_[0]: .4f}, R={R_l: .4f}")

# ----------------------------
# Plot comparatif
# ----------------------------
plt.figure()
plt.scatter(x, y, s=20, label="données")

x_plot = np.linspace(x.min(), x.max(), 200).reshape(-1, 1)

# OLS
plt.plot(x_plot, ols.predict(x_plot), label="OLS")

# Ridge lambda = 0.1
ridge_01 = Ridge(alpha=0.1, fit_intercept=True)
ridge_01.fit(X, y)
plt.plot(x_plot, ridge_01.predict(x_plot), label="Ridge λ=0.1")

# LASSO lambda = 0.1
lasso_01 = Lasso(alpha=0.1, fit_intercept=True, max_iter=10000)
lasso_01.fit(X, y)
plt.plot(x_plot, lasso_01.predict(x_plot), label="LASSO λ=0.1")

# Ridge lambda = 1
ridge_01 = Ridge(alpha=1, fit_intercept=True)
ridge_01.fit(X, y)
plt.plot(x_plot, ridge_01.predict(x_plot), label="Ridge λ=1.0")

# LASSO lambda = 1
lasso_1 = Lasso(alpha=1.0, fit_intercept=True, max_iter=10000)
lasso_1.fit(X, y)
plt.plot(x_plot, lasso_1.predict(x_plot), label="LASSO λ=1.0")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Comparaison OLS / Ridge / LASSO (data3)")
plt.legend()
plt.tight_layout()
plt.savefig("data3_ols_ridge_lasso.png", dpi=200)
plt.show()

