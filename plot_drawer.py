import matplotlib.pyplot as plt

train_set_accuracy = [42.96, 43.95, 50.19, 62.58, 70.85, 77.5, 80.99, 85.59, 85.68, 86.16, 86.36, 90.03, 88.78, 90.64, 90.57, 92.03, 90.76, 93.18, 92.63, 92.41]
dev_set_accuracy = [36.79, 37.25, 40.48, 45.07, 49.68, 50.32, 48.78, 56.90, 57.90, 65.08, 65.10, 66.62, 66.43, 66.03, 71.41, 72.85, 71.48, 73.28, 74.60, 72.31]

epochs = [i for i in range(50, 1001, 50)]

print(epochs)

plt.plot(epochs, train_set_accuracy, label="training set accuracy")
plt.plot(epochs, dev_set_accuracy, label="dev set accuracy")
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.legend()
plt.show()