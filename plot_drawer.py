import matplotlib.pyplot as plt
import json

def plot_train_dev_set_accuracy(train_set_accuracy, dev_set_accuracy, epochs, title):
    plt.plot(epochs, train_set_accuracy, label="training set accuracy")
    plt.plot(epochs, dev_set_accuracy, label="dev set accuracy")
    #plt.title(title)
    plt.xlabel("epochs")
    plt.ylabel("accuracy (%)")
    plt.ylim([35, 100])
    plt.legend()
    plt.show()
    plt.close()

train_set_accuracy = [42.96, 43.95, 50.19, 62.58, 70.85, 77.5, 80.99, 85.59, 85.68, 86.16, 86.36, 90.03, 88.78, 90.64, 90.57, 92.03, 90.76, 93.18, 92.63, 92.41]
dev_set_accuracy = [36.79, 37.25, 40.48, 45.07, 49.68, 50.32, 48.78, 56.90, 57.90, 65.08, 65.10, 66.62, 66.43, 66.03, 71.41, 72.85, 71.48, 73.28, 74.60, 72.31]

#ResNet2ndIter
train_set_accuracy = [61.66, 70.87, 74.65, 76.11, 78.10, 79.71, 80.27, 81.91, 82.42, 81.26, 82.56, 82.12, 82.06, 81.38, 83.61, 82.91, 83.86, 82.64, 85.43, 83.59,]
dev_set_accuracy =   [51.57, 55.81, 58.92, 62.11, 59.57, 63.29, 62.55, 64.09, 67.00, 64.49, 67.95, 66.67, 67.58, 67.32, 65.47, 64.15, 68.33, 67.13, 69.30, 67.52,]
epochs = [i for i in range(50, 1001, 50)]
plot_train_dev_set_accuracy(train_set_accuracy, dev_set_accuracy, epochs, "Javított ResNet második tanítás")


def plot_trainig_results(file_location, title = "", epochs =  [i for i in range(50, 1001, 50)]):
    f = open(file_location)
    data = json.load(f)
    f.close()
    train_set_accuracy = data["training_set_accuracies"]
    print(train_set_accuracy)
    dev_set_accuracy = data["dev_set_accuracies"]
    print(dev_set_accuracy)
    plot_train_dev_set_accuracy(train_set_accuracy, dev_set_accuracy, epochs, title=title)


plot_trainig_results("../ResNet_results.txt",  "ResNet első tanítás")
plot_trainig_results("./VGG_BATCH_NORM_NO_NORM_results.txt",  "VGG16ext első tanítás", epochs=[i for i in range(25, 2000, 25)])
plot_trainig_results("./VGG_BATCH_NORM_NO_NORM_SECOND_ITER_results.txt",  "VGG16ext első tanítás", epochs=[i for i in range(25, 2000, 25)])