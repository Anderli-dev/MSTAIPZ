# Імпорт необхідних бібліотек
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Завантаження даних
data = pd.read_csv('data_multivar_nb.txt', sep='\t')  # або sep=',' якщо csv

# Припустимо, останній стовпець - цільова змінна
X = data.iloc[:, :-1]  # ознаки
y = data.iloc[:, -1]   # ціль

# 2. Розділення на тренувальний та тестовий набори
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Масштабування ознак (для SVM важливо)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Навчання моделі SVM
svm_model = SVC(kernel='rbf', random_state=42)
svm_model.fit(X_train_scaled, y_train)
y_pred_svm = svm_model.predict(X_test_scaled)

# 5. Навчання моделі наївного байєса
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
y_pred_nb = nb_model.predict(X_test)

# 6. Розрахунок метрик
def print_metrics(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    rec = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    print(f"{model_name}:\n  Accuracy: {acc:.2f}\n  Precision: {prec:.2f}\n  Recall: {rec:.2f}\n  F1-score: {f1:.2f}\n")

print_metrics(y_test, y_pred_svm, "SVM")
print_metrics(y_test, y_pred_nb, "Naive Bayes")

# 7. Висновок
print("Висновок: Модель з вищими показниками (Accuracy та F1) є кращим вибором для даних.")
