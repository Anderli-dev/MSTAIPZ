# utilities.py
# Допоміжна функція для візуалізації класифікатора

import numpy as np
import matplotlib.pyplot as plt

def visualize_classifier(classifier, X, y):
    # Визначаємо мінімальні та максимальні значення для побудови сітки
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    step_size = 0.01  # крок сітки

    # Генеруємо сітку точок
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step_size),
                         np.arange(y_min, y_max, step_size))

    # Робимо передбачення для кожної точки сітки
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Малюємо карту рішень
    plt.contourf(xx, yy, Z, alpha=0.4)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=75, edgecolor='black', marker='o')

    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('Visualization of classifier')
    plt.show()
