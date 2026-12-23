import pickle, numpy as np, datetime as dt, collections
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
F = pickle.load(open("/tmp/filas.pkl", "rb"))
# máscara de bloqueo del haz: píxeles con nube fría frecuente donde el radar casi nunca ve eco
cnt = collections.defaultdict(lambda: np.zeros((450, 375, 2)))
for r, k, X, y, ij, *_ in F:
    fr = X[:, 0] < 220
    np.add.at(cnt[r], (ij[fr, 0], ij[fr, 1], 0), 1)
    np.add.at(cnt[r], (ij[fr, 0], ij[fr, 1], 1), (y[fr] >= 20))
bloq = {r: (c[..., 0] >= 6) & (c[..., 1] / np.maximum(c[..., 0], 1) < 0.08) for r, c in cnt.items()}
print({r: int(b.sum()) for r, b in bloq.items()})
X, Y, D, RAD, A = [], [], [], [], []
for r, k, x, y, ij, da in F:
    keep = ~bloq[r][ij[:, 0], ij[:, 1]]
    X.append(x[keep]); Y.append(y[keep]); A.append(da[keep]); D += [dt.datetime.utcfromtimestamp(k - 43200).date().day] * int(keep.sum()); RAD += [r] * int(keep.sum())
X, Y, D, RAD, A = np.concatenate(X), np.concatenate(Y), np.array(D), np.array(RAD), np.concatenate(A)
print(X.shape, collections.Counter(D))


def ajustar(Xa, Ya):
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200)
    clf.fit(Xa, Ya >= 20)
    m = Ya >= 20
    reg = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200)
    reg.fit(Xa[m], Ya[m])
    return clf, reg


def predecir(mod, Xa, umbral=0.5):
    clf, reg = mod
    p = clf.predict_proba(Xa)[:, 1]
    return np.where(p >= umbral, reg.predict(Xa), 0.0), p


def puntajes(y, d):
    out = []
    for u in (20, 30, 40, 45):
        o, p = y >= u, d >= u
        h, m, f = (o & p).sum(), (o & ~p).sum(), (~o & p).sum()
        out.append(f"≥{u} CSI {h/max(h+m+f,1):.2f} sesgo {(h+f)/max(h+m,1):.2f}")
    return " | ".join(out)


if __name__ == "__main__":
    import sys; sys.path.insert(0, '.')
    from modelo3d import goes_radar as R
    allp, ally, allb = [], [], []
    for dia in sorted(set(D)):
        tr, te = D != dia, D == dia
        mod = ajustar(X[tr], Y[tr])
        pr, p = predecir(mod, X[te], 0.35)
        allp.append(pr); ally.append(Y[te]); allb.append(A[te])
        print(dia, "modelo:", puntajes(Y[te], pr)); print(dia, "actual:", puntajes(Y[te], A[te]))
    print("TOTAL modelo:", puntajes(np.concatenate(ally), np.concatenate(allp)))
    print("TOTAL actual:", puntajes(np.concatenate(ally), np.concatenate(allb)))
    pickle.dump((np.concatenate(ally), np.concatenate(allp), np.concatenate(allb)), open("/tmp/cv.pkl","wb"))
    mod = ajustar(X, Y)
    pickle.dump({"clf": mod[0], "reg": mod[1], "rasgos": "v1"}, open("laboratorio_radarsat/radarsat_ml.pkl", "wb"))
