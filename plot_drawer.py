from typing import List
import matplotlib.pyplot as plt
import json
import os


def plot_accuracy(first_dataset_accuracy, second_dataset_accuracy, epochs: List[int],  third_dataset=None, title="", first_dataset_label="training set pontosság",  second_dataset_label="dev set pontosság"):
    plt.plot(epochs, first_dataset_accuracy, label=first_dataset_label)
    plt.plot(epochs, second_dataset_accuracy, label=second_dataset_label)
    if third_dataset:
        plt.plot(epochs, third_dataset, label="teszt set pontosság")
    # plt.title(title)
    plt.xlabel("epoch")
    plt.ylabel("pontosság (%)")
    # for idx, epoch  in enumerate(range(0, 5000, 550)):
    #    r = 0.9 - 0.1*idx
    #    g = 0.05*idx
    #    plt.axvline(x=epoch,color=(r, g, 0.9))
    #    plt.text(epoch+10, 45, f'{20 + 20*idx} db Miccai2017-es adat', rotation=-90)
    plt.ylim([65, 100])
    plt.xlim(-10, epochs[-1] + 10)
    plt.legend()
    plt.show()
    plt.close()


# VGG first training
train_set_accuracy = [42.96, 43.95, 50.19, 62.58, 70.85, 77.5, 80.99, 85.59, 85.68,
                      86.16, 86.36, 90.03, 88.78, 90.64, 90.57, 92.03, 90.76, 93.18, 92.63, 92.41]
dev_set_accuracy = [36.79, 37.25, 40.48, 45.07, 49.68, 50.32, 48.78, 56.90, 57.90,
                    65.08, 65.10, 66.62, 66.43, 66.03, 71.41, 72.85, 71.48, 73.28, 74.60, 72.31]
epochs = [i for i in range(50, 1001, 50)]
#plot_accuracy(train_set_accuracy, dev_set_accuracy, epochs=epochs)

# ResNet2ndIter
train_set_accuracy = [61.66, 70.87, 74.65, 76.11, 78.10, 79.71, 80.27, 81.91, 82.42,
                      81.26, 82.56, 82.12, 82.06, 81.38, 83.61, 82.91, 83.86, 82.64, 85.43, 83.59, ]
dev_set_accuracy = [51.57, 55.81, 58.92, 62.11, 59.57, 63.29, 62.55, 64.09, 67.00,
                    64.49, 67.95, 66.67, 67.58, 67.32, 65.47, 64.15, 68.33, 67.13, 69.30, 67.52, ]
epochs = [i for i in range(50, 1001, 50)]
#plot_accuracy(train_set_accuracy, dev_set_accuracy, epochs=epochs)


def load_dataset_accuracies(file_location, first_dataset_key="training_set_accuracies", second_dataset_key="dev_set_accuracies"):
    f = open(file_location)
    data = json.load(f)
    f.close()
    first_dataset_accuracy = data[first_dataset_key]
    second_dataset_accuracy = data[second_dataset_key]
    return (first_dataset_accuracy, second_dataset_accuracy)


def plot_trainig_results(first_dataset_accuracy, second_dataset_accuracy, title="", epochs=[i for i in range(50, 1001, 50)], first_dataset_label="training set pontosság",  second_dataset_label="dev set pontosság"):
    plot_accuracy(first_dataset_accuracy, second_dataset_accuracy, epochs, title=title,
                  first_dataset_label=first_dataset_label, second_dataset_label=second_dataset_label)


# plot_trainig_results(*load_dataset_accuracies("../ResNet_results.txt"))
#plot_trainig_results("./VGG_BATCH_NORM_NO_NORM_results.txt",  "VGG16ext első tanítás", epochs=[i for i in range(25, 2000, 25)])
#plot_trainig_results("./VGG_BATCH_NORM_NO_NORM_SECOND_ITER_results.txt",  "VGG16ext első tanítás", epochs=[i for i in range(25, 2000, 25)])
#plot_trainig_results("./VGG_Ext_BN_NO_NORM_results.txt",  "VGG16ext második tanítás", epochs=[i for i in range(25, 3000, 25)])
#plot_trainig_results(*load_train_and_dev_set_accuracy("./VGG_BATCH_NORM_NO_NORM_results.txt"),  "VGG_Ext_BN_NO_NORM_results.txt", epochs=[i for i in range(25, 2000, 25)])
#plot_trainig_results(*load_train_and_dev_set_accuracy("./VGG_BATCH_NORM_NO_NORM_SECOND_ITER_results.txt"),  "VGG_Ext_BN_NO_NORM_results.txt", epochs=[i for i in range(25, 2000, 25)])
# plot_trainig_results(*load_dataset_accuracies("./results/RESNET_FREEZE_results.txt"),
# epochs=[i for i in range(25, 2000, 25)])
#plot_trainig_results(*load_dataset_accuracies("./results/VGG_Ext_FOURTH_ITER_FREEZE_results.txt"),
#                     epochs=[i for i in range(0, 1400, 25)])
#plot_trainig_results(*load_dataset_accuracies("results/RESNET_FREEZE_FIXED_results.txt"),
#                     "RESNET_FREEZE_FIXED_results.txt", epochs=[i for i in range(25, 2000, 25)])
#plot_trainig_results(*load_train_and_dev_set_accuracy("./ResNet_results.txt"),  "VGG_Ext_BN_NO_NORM_results.txt", epochs=[i for i in range(25, 1000, 50)])
# plot_trainig_results(*load_train_and_dev_set_accuracy("./VGG_Ext_FOURTH_ITER_FREEZE_results.txt"),
#                     "VGG_Ext_BN_NO_NORM_results.txt", epochs=[i for i in range(25, 1401, 25)])
# plot_trainig_results(*load_train_and_dev_set_accuracy("./RESNET_POINT_FREEZE_results.txt"),
#                     "VGG_Ext_BN_NO_NORM_results.txt", epochs=[i for i in range(25, 2000, 25)])

# train, dev = load_train_and_dev_set_accuracy(
#    "./VGG_Ext_BN_NO_NORM_results.txt")
# train2, dev2 = load_train_and_dev_set_accuracy(
#    "./VGG_Ext_THIRD_ITER_results.txt")

# train.extend(train2)
# dev.extend(dev2)
#plot_trainig_results(train, dev, epochs=[i for i in range(25, 4975, 25)])


# transfer_learning_train_accuracy = [85.10, 86.50, 84.02, 86.99, 84.44,
#                                    84.41, 88.65, 86.42, 68.11, 84.15, 87.24, 89.84, 90.86, 91.27, 90.36]
# transfer_learning_test_accuracy = [71.14, 78.51, 68.88, 76.78, 72.27,
#                                   71.86, 73.16, 73.94, 59.16, 73.68, 77.37, 79.23, 79.60, 78.42, 77.7]

# plot_trainig_results(transfer_learning_train_accuracy, transfer_learning_test_accuracy, epochs=[
#                     i for i in range(50, 775, 50)], second_dataset_label="test set pontosság")

#iterative_transfer_learning_train_set_accuracy = []
#iterative_transfer_learning_test_set_accuracy = []
#
## for i in range(10):
##    (train, test) = load_dataset_accuracies(f'RESNET_TRANSFER_LEARNING_ITER_STACOM_EXCLUDE__{i}_results.txt',first_dataset_key="training_set_accuracies" , second_dataset_key="test_set_accuracies")
##    iterative_transfer_learning_train_set_accuracy.extend(train)
##    iterative_transfer_learning_test_set_accuracy.extend(test)
##iterative_transfer_learning_test_set_accuracy = [68.53, 77.76, 77.17, 77.23, 78.95, 73.86, 79.34, 79.62, 81.65, 80.47]
##plot_trainig_results(first_dataset_accuracy=iterative_transfer_learning_train_set_accuracy, second_dataset_accuracy=iterative_transfer_learning_test_set_accuracy, epochs=[i for i in range(0, 6000, 600)], second_dataset_label="teszt set pontosság")
##epochs = []
##train_accuracies = []
##dev_accuracies = []
##test_accuracies = []
##
#files = [f for f in os.listdir(os.path.join("results","ResNetQbCTransferLearningWithFreezeTargetAndSourceDomain")) if os.path.isfile(os.path.join("results","ResNetQbCTransferLearningWithFreezeTargetAndSourceDomain", f))
#         if f.find("ResNetCommitteeMember") != -1]
#print(files)
#cm1_train = []
#cm1_test = []
#
#cm2_train = []
#cm2_test = []
#for f in files:
#    print(f)
#    (train_set_acc, test_set_acc) = load_dataset_accuracies(
#        os.path.join("results","ResNetQbCTransferLearningWithFreezeTargetAndSourceDomain",f ), second_dataset_key="test_set_accuracies")
#    if(f.find("001") != -1):
#        cm1_train.extend(train_set_acc)
#        cm1_test.extend(test_set_acc)
#    else:
#        cm2_train.extend(train_set_acc)
#        cm2_test.extend(test_set_acc)
#for c in cm1_test:
#    print(c)
#epochs = [e for e in range(0, 3300, 50)]
#
##plt.plot(epochs, cm1_train, label="ResNet1 train set pontosság")
#plt.plot(epochs, cm1_test, label="ResNet1 teszt set pontosság")
##plt.plot(epochs, cm2_train, label="ResNet2 train set pontosság")
#plt.plot(epochs, cm2_test, label="ResNet2 teszt set pontosság")
#for idx, epoch in enumerate(range(0, 5000, 550)):
#    r = 0.9 - 0.1*idx
#    g = 0.05*idx
#    plt.axvline(x=epoch, color=(r, g, 0.9))
#    plt.text(epoch+45, 10,
#             f'{20 + 20*idx} db Miccai2017-es adat', rotation=-90)
#plt.xlim(-10, epochs[-1] + 10)
#plt.ylim([0, 100])
#plt.legend()
#plt.show()


#plot_trainig_results(*load_dataset_accuracies(os.path.join("results","KLdiv_Source_Target_results.txt"), second_dataset_key="test_set_accuracies"), epochs=[i for i in range(0, 3000, 50)], second_dataset_label="teszt set pontosság")