"""Quick per-fold check of one arm vs lp_LB.  python src/quick.py out/vlmB fold_TFD"""
import json, sys, numpy as np
sys.path.insert(0, '/Users/justin/School/experiments/ian_dino_layers')
from common import table
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
rows, y, area = table(); y = np.asarray(y)
P = json.load(open(f'/Users/justin/School/Fall2026/changeDetection/{sys.argv[1]}/{sys.argv[2]}/probs.json'))
ids = np.array([int(k) for k in P]); p = np.array([P[str(i)] for i in ids]); pr = p.argmax(1)
lp = np.nan_to_num(np.load('/Users/justin/School/experiments/ian_dino_layers/out/lp_LB/oof.npy'))[ids, :4].argmax(1)
f = lambda a, b: f1_score(a, b, labels=[0, 1, 2, 3], average='macro', zero_division=0)
b = np.isin(y[ids], [0, 2, 3])
print(sys.argv[1], sys.argv[2], 'n', len(ids), 'true', np.bincount(y[ids], minlength=4), 'pred', np.bincount(pr, minlength=4))
print(' macroF1', round(f(y[ids], pr), 3), 'per class', f1_score(y[ids], pr, labels=[0, 1, 2, 3], average=None, zero_division=0).round(2),
      'AUC damaged-vs-intact', round(roc_auc_score(y[ids][b] >= 2, p[b, 2:].sum(1)), 3), 'prob std', p.std(0).round(3))
print(' lp_LB macroF1', round(f(y[ids], lp), 3))
print(confusion_matrix(y[ids], pr, labels=[0, 1, 2, 3]))
