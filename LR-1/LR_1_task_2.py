import numpy as np
from sklearn import preprocessing

# -----------------------
# Вхідні дані
# -----------------------
input_data = np.array([
    [ 5.1, -3.4, -2.7],
    [-2.2,  6.7,  3.1],
    [ 3.8,  1.2, -4.5],
    [ 7.4, -8.9,  2.2]
])
threshold = 2.4

print("Original input_data:\n", input_data)

# -----------------------
# 1. Бінаризація
# -----------------------
binarizer = preprocessing.Binarizer(threshold=threshold)
data_binarized = binarizer.transform(input_data)
print("\nBinarized data (threshold={}):\n{}".format(threshold, data_binarized))

# -----------------------
# 2. Виключення середнього (standardization)
# -----------------------
print("\nBEFORE standardization:")
print("Mean =", input_data.mean(axis=0))
print("Std deviation =", input_data.std(axis=0))

data_scaled = preprocessing.scale(input_data)
print("\nAFTER standardization:")
print("Mean =", data_scaled.mean(axis=0))
print("Std deviation =", data_scaled.std(axis=0))

# -----------------------
# 3. Масштабування MinMax
# -----------------------
data_scaler_minmax = preprocessing.MinMaxScaler(feature_range=(0, 1))
data_scaled_minmax = data_scaler_minmax.fit_transform(input_data)
print("\nMin max scaled data:\n", data_scaled_minmax)

# -----------------------
# 4. Нормалізація (L1 і L2)
# -----------------------
data_normalized_l1 = preprocessing.normalize(input_data, norm='l1')
data_normalized_l2 = preprocessing.normalize(input_data, norm='l2')
print("\nl1 normalized data:\n", data_normalized_l1)
print("\nl2 normalized data:\n", data_normalized_l2)
