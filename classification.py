import numpy as np
import matplotlib.pyplot as plt
import classif

# ============================
# 1) Récupération paramètres depuis classif.py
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
       
        # labels d'outliers : on les répartit aléatoirement
        yout = rng.choice([-1, 1], size=nout)

        X = np.vstack([X, xout])
        y = np.concatenate([y, yout])

    return X, y

# ============================
# 3) OLS / Ridge "classeurs"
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
    I = np.eye(d)  # on pénalise aussi beta0 si tu veux coller au TP ridge
    beta = np.linalg.inv(Xb.T @ Xb + n * lam * I) @ (Xb.T @ y)
    return beta

def predict(beta, X):
    n = X.shape[0]
    Xb = np.column_stack([np.ones(n), X])
    scores = Xb @ beta
    return np.where(scores >= 0, 1, -1)

def accuracy(y, yhat):
    return np.mean(y == yhat)

# ============================
# 4) Affichage hyperplans
# ============================
def plot_hyperplanes(X, y, beta_ols, beta_ridge, lam, title=""):
    plt.figure()

    plt.scatter(X[y == 1, 0], X[y == 1, 1], s=20, label="classe +1")
    plt.scatter(X[y == -1, 0], X[y == -1, 1], s=20, label="classe -1")

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    xs = np.linspace(x_min, x_max, 200)

    def draw_line(beta, label):
        b0, b1, b2 = beta
        if abs(b2) > 1e-12:
            ys = -(b0 + b1 * xs) / b2
            plt.plot(xs, ys, label=label)

    draw_line(beta_ols, "OLS")
    draw_line(beta_ridge, f"Ridge λ={lam}")

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ============================
# 5) Expérience Q2
# ============================
def experiment(n0, n1, lam=0.1, nout=0, cov_type=1, seed=0):
    X, y = generate_data(n0=n0, n1=n1, nout=nout, cov_type=cov_type, seed=seed)

    beta_ols = fit_ols_classifier(X, y)
    beta_r   = fit_ridge_classifier(X, y, lam=lam)

    y_ols = predict(beta_ols, X)
    y_r   = predict(beta_r, X)

    print(f"\n--- n0={n0}, n1={n1}, nout={nout}, cov_type={cov_type}, λ={lam} ---")
    print("Acc OLS   =", accuracy(y, y_ols))
    print("Acc Ridge =", accuracy(y, y_r))

    plot_hyperplanes(
        X, y, beta_ols, beta_r, lam,
        title=f"OLS vs Ridge (n0={n0}, n1={n1}, nout={nout}, cov={cov_type})"
    )

# Tests tailles d'échantillons
configs = [(20, 20), (50, 50), (100, 100), (200, 200)]
for n0, n1 in configs:
    experiment(n0, n1, lam=0.1, nout=0, cov_type=1, seed=0)


experiment(100, 100, lam=0.1, nout=0, seed=0)
experiment(100, 100, lam=0.1, nout=20, seed=0)
experiment(100, 100, lam=0.1, nout=50, seed=0)
