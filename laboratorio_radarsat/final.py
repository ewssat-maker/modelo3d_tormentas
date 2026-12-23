import sys, pickle, numpy as np
sys.path.insert(0, '.')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, GroupKFold
exec(open("laboratorio_radarsat/modelo.py").read().split("def ajustar")[0])
P = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200)
oof = cross_val_predict(HistGradientBoostingRegressor(**P), X, Y, groups=D, cv=GroupKFold(n_splits=len(set(D))))
reg = HistGradientBoostingRegressor(**P).fit(X, Y)
qs = np.linspace(0, 1, 1001)
s = 0.5 * oof / 50 + 0.5 * A / 50
m = {"reg": reg, "q_score": np.quantile(s, qs).astype("float32"), "q_dbz": np.quantile(Y, qs).astype("float32"),
     "rasgos": ["bt13", "bt_ab", "min5", "min12", "dif12", "tex", "wv", "sw", "ry", "ry_g", "km", "dmin"],
     "entrenado": "RMA20+RMA11, 17-23/12/2026, 145 cuadros", "version": 1}
pickle.dump(m, open("modelo3d/radarsat_ml.pkl", "wb"), protocol=4)
import sklearn, os; print(sklearn.__version__, os.path.getsize("modelo3d/radarsat_ml.pkl"))
