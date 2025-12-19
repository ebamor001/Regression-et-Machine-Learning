import numpy as np
import matplotlib.pyplot as plt
import classif
from sklearn.linear_model import LogisticRegression

# ============================
# 1) Paramètres depuis classif.py
# ============================
def as_vec(v):
    v = np.array(v)
    return v.reshape(-1)

def get_mu0_mu1():  
    return as_vec(classif.mu0), as_vec(classif.mu1)

def get_sigmas(cov_type=1):
    return np.array(classif.Sigma0), np.array(classif.Sigma1)

def get_outlier_params():
    return as_vec(classif.muout), np.array(classif.Sigmaout)

# ============================
# 2) Génération de données
# ============================
def generate_data(n0=50, n1=50, nout=0, cov_type=1, seed=0):
    rng = np.random.default_rng(seed)

    mu0, mu1 = get_mu0_mu1()
    S0, S1 = get_sigmas(cov_type=cov_type)

    x0 = rng.multivariate_normal(mu0, S0, size=n0)
    x1 = rng.multivariate_normal(mu1, S1, size=n1)

    y0 = -np.ones(n0, dtype=int)
    y1 =  np.ones(n1, dtype=int)

    X = np.vstack([x0, x1])
    y = np.concatenate([y0, y1])

    # Outliers
    if nout > 0:
        muout, Sout = get_outlier_params()
        xout = rng.multivariate_normal(muout, Sout, size=nout)
        yout = rng.choice([-1, 1], size=nout)

        X = np.vstack([X, xout])
        y = np.concatenate([y, yout])

    return X, y

# ============================
# 3) OLS / Ridge
# ============================
def fit_ols_classifier(X, y):
    n = X.shape[0]
    Xb = np.column_stack([np.ones(n), X])
    beta = np.linalg.inv(Xb.T @ Xb) @ (Xb.T @ y)
    return beta

def fit_ridge_classifier(X, y, lam):
    n = X.shape[0]
    Xb = np.column_stack([np.ones(n), X])
    d = Xb.shape[1]
    I = np.eye(d)  # pénalise aussi beta0
    beta = np.linalg.inv(Xb.T @ Xb + n * lam * I) @ (Xb.T @ y)
    return beta

def predict_affine(beta, X):
    n = X.shape[0]
    Xb = np.column_stack([np.ones(n), X])
    scores = Xb @ beta
    return np.where(scores >= 0, 1, -1)

def accuracy(y, yhat):
    return np.mean(y == yhat)

# ============================
# 4) Logistique sklearn
# ============================
def fit_logistic_classifier(X, y, lam):
    # Correspondance simple : C = 1/lam
    # (Si lam très petit, on évite division par 0)
    C = 1.0 / max(lam, 1e-12)

    clf = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        fit_intercept=True,
        max_iter=2000
    )
    clf.fit(X, y)
    return clf

# ============================
# 5) Plot hyperplans
# ============================
def plot_three(X, y, beta_ols, beta_ridge, clf_log, lam, title=""):
    plt.figure()

    plt.scatter(X[y == 1, 0], X[y == 1, 1], s=20, label="classe +1")
    plt.scatter(X[y == -1, 0], X[y == -1, 1], s=20, label="classe -1")

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    xs = np.linspace(x_min, x_max, 200)

    def draw_line_beta(beta, label):
        b0, b1, b2 = beta
        if abs(b2) > 1e-12:
            ys = -(b0 + b1 * xs) / b2
            plt.plot(xs, ys, label=label)

    # OLS / Ridge
    draw_line_beta(beta_ols, "OLS")
    draw_line_beta(beta_ridge, f"Ridge λ={lam}")

    # Logistique : w0 + w1 x1 + w2 x2 = 0
    w0 = clf_log.intercept_[0]
    w1, w2 = clf_log.coef_[0]

    if abs(w2) > 1e-12:
        ys = -(w0 + w1 * xs) / w2
        plt.plot(xs, ys, label=f"Logistique λ={lam}")

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ============================
# 6) Expériences Q4-Q5
# ============================
def experiment(n0, n1, lam=0.1, nout=0, cov_type=1, seed=0):
    X, y = generate_data(n0=n0, n1=n1, nout=nout, cov_type=cov_type, seed=seed)

    beta_ols = fit_ols_classifier(X, y)
    beta_r   = fit_ridge_classifier(X, y, lam=lam)
    clf_log  = fit_logistic_classifier(X, y, lam=lam)

    y_ols = predict_affine(beta_ols, X)
    y_r   = predict_affine(beta_r, X)
    y_log = clf_log.predict(X)

    print(f"\n--- n0={n0}, n1={n1}, nout={nout}, λ={lam} ---")
    print("Acc OLS        =", accuracy(y, y_ols))
    print("Acc Ridge      =", accuracy(y, y_r))
    print("Acc Logistique =", accuracy(y, y_log))

    plot_three(
        X, y, beta_ols, beta_r, clf_log, lam,
        title=f"OLS vs Ridge vs Logistique (n0={n0}, n1={n1}, nout={nout})"
    )

# ============================
# Q4 : tailles sans outliers
# ============================
configs = [(20, 20), (50, 50), (100, 100), (200, 200)]
for n0, n1 in configs:
    experiment(n0, n1, lam=0.1, nout=0, seed=0)

# ============================
# Q5 : effet des outliers
# ============================
for nout in [0, 20, 50]:
    experiment(100, 100, lam=0.1, nout=nout, seed=0)
