import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn import model_selection
from utilities import visualize_classifier

# -----------------------
# Вхідні дані (X) і мітки (y)
# -----------------------
X = np.array([
    [3.1, 7.2], [4, 6.7], [2.9, 8],
    [5.1, 4.5], [6, 5], [5.6, 5],
    [3.3, 0.4], [3.9, 0.9], [2.8, 1],
    [0.5, 3.4], [1, 4], [0.6, 4.9]
])
y = np.array([0, 0, 0,   # клас 0
              1, 1, 1,   # клас 1
              2, 2, 2,   # клас 2
              3, 3, 3])  # клас 3

# -----------------------
# Створення наївного байєсовського класифікатора
# -----------------------
classifier = GaussianNB()

# Навчання
classifier.fit(X, y)

# Прогноз на тих же даних
y_pred = classifier.predict(X)

# Оцінка якості (accuracy)
accuracy = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Accuracy of Naive Bayes classifier =", round(accuracy, 2), "%")

# Візуалізація результатів
visualize_classifier(classifier, X, y)

# -----------------------
# Перехресна перевірка (3-fold cross validation)
# -----------------------
num_folds = 3
accuracy_values = model_selection.cross_val_score(classifier, X, y, scoring='accuracy', cv=num_folds)
precision_values = model_selection.cross_val_score(classifier, X, y, scoring='precision_weighted', cv=num_folds)
recall_values = model_selection.cross_val_score(classifier, X, y, scoring='recall_weighted', cv=num_folds)
f1_values = model_selection.cross_val_score(classifier, X, y, scoring='f1_weighted', cv=num_folds)

print("Cross Validation Results (3-fold):")
print("Accuracy:", round(100 * accuracy_values.mean(), 2), "%")
print("Precision:", round(100 * precision_values.mean(), 2), "%")
print("Recall:", round(100 * recall_values.mean(), 2), "%")
print("F1:", round(100 * f1_values.mean(), 2), "%")
