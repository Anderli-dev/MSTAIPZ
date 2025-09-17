import numpy as np
from sklearn import preprocessing

# -----------------------
# Вхідні дані (завдання 2.1)
# -----------------------
input_data = np.array([[5.1, -2.9, 3.3],
                       [-1.2, 7.8, -6.1],
                       [3.9, 0.4, 2.1],
                       [7.3, -9.9, -4.5]])

print("Original input_data:\n", input_data)

# -----------------------
# 2.1.1 Бінаризація
# -----------------------
threshold = 2.1
binarizer = preprocessing.Binarizer(threshold=threshold)
data_binarized = binarizer.transform(input_data)
print("\nBinarized data (threshold={}):\n{}".format(threshold, data_binarized))

# -----------------------
# 2.1.2 Виключення середнього (standardization / zero mean unit variance)
# -----------------------
print("\nBEFORE standardization:")
print("Mean =", input_data.mean(axis=0))
print("Std deviation =", input_data.std(axis=0))

data_scaled = preprocessing.scale(input_data)  # (x - mean) / std
print("\nAFTER standardization:")
print("Mean =", data_scaled.mean(axis=0))
print("Std deviation =", data_scaled.std(axis=0))

# -----------------------
# 2.1.3 Масштабування MinMax (в діапазон 0..1)
# -----------------------
data_scaler_minmax = preprocessing.MinMaxScaler(feature_range=(0, 1))
data_scaled_minmax = data_scaler_minmax.fit_transform(input_data)
print("\nMin max scaled data:\n", data_scaled_minmax)

# -----------------------
# 2.1.4 Нормалізація (L1 і L2)
# -----------------------
data_normalized_l1 = preprocessing.normalize(input_data, norm='l1')
data_normalized_l2 = preprocessing.normalize(input_data, norm='l2')
print("\nl1 normalized data:\n", data_normalized_l1)
print("\nl2 normalized data:\n", data_normalized_l2)

# -----------------------
# 2.1.5 Кодування міток (Label encoding)
# -----------------------
from sklearn.preprocessing import LabelEncoder

input_labels = ['red', 'black', 'red', 'green', 'black', 'yellow', 'white']
encoder = LabelEncoder()
encoder.fit(input_labels)

print("\nLabel mapping:")
for i, item in enumerate(encoder.classes_):
    print(item, '-->', i)

# Тест кодувальника
test_labels = ['green', 'red', 'black']
encoded_values = encoder.transform(test_labels)
print("\nLabels =", test_labels)
print("Encoded values =", list(encoded_values))

# Декодування чисел назад у мітки
encoded_values_example = [3, 0, 4, 1]
decoded_list = encoder.inverse_transform(encoded_values_example)
print("\nEncoded values =", encoded_values_example)
print("Decoded labels =", list(decoded_list))

with open("LR_1_task_1_output.txt", "w", encoding="utf-8") as f:
    f.write("Original input_data:\n" + str(input_data) + "\n\n")
    f.write("Binarized data (threshold={}):\n{}\n\n".format(threshold, data_binarized))
    f.write("BEFORE standardization:\nMean = {}\nStd deviation = {}\n\n".format(input_data.mean(axis=0), input_data.std(axis=0)))
    f.write("AFTER standardization:\nMean = {}\nStd deviation = {}\n\n".format(data_scaled.mean(axis=0), data_scaled.std(axis=0)))
    f.write("Min max scaled data:\n" + str(data_scaled_minmax) + "\n\n")
    f.write("l1 normalized data:\n" + str(data_normalized_l1) + "\n\n")
    f.write("l2 normalized data:\n" + str(data_normalized_l2) + "\n\n")
    f.write("Label mapping:\n")
    for i, item in enumerate(encoder.classes_):
        f.write(f"{item} --> {i}\n")
    f.write("\nLabels = " + str(test_labels) + "\nEncoded values = " + str(list(encoded_values)) + "\n")
    f.write("\nEncoded values example = " + str(encoded_values_example) + "\nDecoded labels = " + str(list(decoded_list)) + "\n")

print("\nResults also saved to LR_1_task_1_output.txt")
