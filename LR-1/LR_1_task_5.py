import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc
)
from sklearn.model_selection import train_test_split

# -----------------------
# Дані (як у попередніх завданнях)
# -----------------------
X = np.array([
    [3.1, 7.2], [4, 6.7], [2.9, 8],
    [5.1, 4.5], [6, 5], [5.6, 5],
    [3.3, 0.4], [3.9, 0.9], [2.8, 1],
    [0.5, 3.4], [1, 4], [0.6, 4.9]
])
y = np.array([0, 0, 0,
              1, 1, 1,
              2, 2, 2,
              3, 3, 3])

# Для ROC краще мати бінарну задачу → візьмемо лише два класи (0 і 1)
X_bin = X[y < 2]
y_bin = y[y < 2]

# -----------------------
# Розбивка на train/test
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(X_bin, y_bin, test_size=0.3, random_state=42)

# -----------------------
# Навчання моделей
# -----------------------
clf_RF = RandomForestClassifier(n_estimators=10, random_state=42)
clf_LR = LogisticRegression(solver='liblinear')

clf_RF.fit(X_train, y_train)
clf_LR.fit(X_train, y_train)

# -----------------------
# Прогнози й метрики
# -----------------------
for name, clf in [("Random Forest", clf_RF), ("Logistic Regression", clf_LR)]:
    y_pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\n{name}:")
    print("Confusion Matrix:\n", cm)
    print("Accuracy:", round(acc*100, 2), "%")
    print("Precision:", round(prec*100, 2), "%")
    print("Recall:", round(rec*100, 2), "%")
    print("F1:", round(f1*100, 2), "%")

# -----------------------
# ROC-криві
# -----------------------
# Імовірності для позитивного класу (1)
y_prob_RF = clf_RF.predict_proba(X_test)[:, 1]
y_prob_LR = clf_LR.predict_proba(X_test)[:, 1]

fpr_RF, tpr_RF, _ = roc_curve(y_test, y_prob_RF)
fpr_LR, tpr_LR, _ = roc_curve(y_test, y_prob_LR)

auc_RF = auc(fpr_RF, tpr_RF)
auc_LR = auc(fpr_LR, tpr_LR)

# --- Перша ROC-крива (без AUC у легенді)
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF')
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR')
plt.plot([0,1],[0,1],'k-',label='random')
plt.plot([0,0,1,1],[0,1,1,1],'g-',label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC curve (Random Forest vs Logistic Regression)')
plt.show()

# --- Друга ROC-крива (з AUC у легенді)
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF AUC: %.3f' % auc_RF)
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR AUC: %.3f' % auc_LR)
plt.plot([0,1],[0,1],'k-',label='random')
plt.plot([0,0,1,1],[0,1,1,1],'g-',label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC curve with AUC')
plt.show()
