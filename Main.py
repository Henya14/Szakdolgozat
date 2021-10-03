from numpy.lib.function_base import select
import torch
from torch.functional import Tensor
from torch.nn.modules.activation import ReLU
import os
import numpy as np
import json
from matplotlib import image, pyplot as plt, patches
from torch.utils.data import DataLoader
from torch import nn
import time
from DatasetInitialisers import init_stacom2019_datasets
from BoundingBoxConverters import convert_yolo_to_coco
from Custom_VGG_16 import Custom_VGG_16
import Constants


def display_bounding_boxes(pred_bboxes: Tensor, actual_bboxes: Tensor, images: Tensor, epoch_num):
    number_of_images = images.size()[0]
    rows = max(int(number_of_images / 4), 1)
    cols = int(number_of_images / (rows)) + 1
    print(cols, rows)

    fig = plt.figure(figsize=(cols, rows))
    
    for i in range(number_of_images):
        ax = fig.add_subplot(rows, cols, i + 1)
        plt.imshow(images[i, :, :, :].reshape(Constants.NN_IMAGE_INPUT_HEIGHT,
                   Constants.NN_IMAGE_INPUT_WIDTH), interpolation="nearest")
        coco_pred_bbox = convert_yolo_to_coco(pred_bboxes[i, :])
        coco_actual_bbox = convert_yolo_to_coco(actual_bboxes[i, :])
        ax.add_patch(patches.Rectangle((coco_actual_bbox[0], coco_actual_bbox[1]), width=coco_actual_bbox[2],
                                       height=coco_actual_bbox[3], edgecolor="g", facecolor='none'))
        ax.add_patch(patches.Rectangle((coco_pred_bbox[0], coco_pred_bbox[1]), width=coco_pred_bbox[2],
                                       height=coco_pred_bbox[3], edgecolor="r", facecolor='none'))
    #figure = plt.gcf()
    #figure.set_size_inches(8, 6)
    #plt.savefig(f'output/output_epoch{str(epoch_num).zfill(5)}_{time.time()}.png', dpi = 200)
    plt.savefig(f'output/output.png', dpi = 200)
    plt.close()


class Heart_BBox_Model():
    def __init__(self) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = 1
        self.total_num_of_epochs = 2
        self.learning_rate = 0.0001
        self.model = Custom_VGG_16().to(self.device)
        self.loss_function = nn.MSELoss()
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=self.learning_rate, momentum=0.9)
        self.print_interval = 100
        self.save_interval = 10
        self.init_training_data()
        self.model_save_dir = "model\\" 
        
    def init_training_data(self):
        self.train_dataset, self.dev_dataset, self.test_dataset = init_stacom2019_datasets()

        self.train_data_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True)
        self.dev_data_loader = DataLoader(
            self.dev_dataset, batch_size=self.batch_size, shuffle=True)

#    def accuracy(self, Y_pred, Y):
#        iou_sum = 0
#        num_of_samples = Y_pred.size()[0]
#        for i in range(num_of_samples):
#            iou_sum += intersection_over_union(Y_pred[i, :], Y[i, :])
#        print("iou_sum", iou_sum)
#        return (iou_sum / num_of_samples) * 100

    def train(self):
        if(not os.path.exists(self.model_save_dir)):
            os.mkdir(self.model_save_dir)
        mini_batches_per_step = int(
                            len(self.train_dataset)/self.batch_size) + 1
        start = time.time()
        for epoch_num in range(self.total_num_of_epochs):
            if (epoch_num + 1) % self.save_interval == 0:
                torch.save(self.model.state_dict(), os.path.join(self.model_save_dir, f'epoch{str(epoch_num).zfill(5)}.pt'))
            for mini_batch_num, data in enumerate(self.train_data_loader):
                #bounding_boxes = normalise_bbox(data["boundingbox"])
                bounding_boxes = (data["boundingbox"]).to(self.device)
            
                images = (data["image"]).to(self.device)
                self.optimizer.zero_grad()
                Y_pred = self.model(images)

                loss = self.loss_function(Y_pred, bounding_boxes)
                loss.backward()
                self.optimizer.step()
                if (mini_batch_num + 1) % self.print_interval == 0:
                    with torch.no_grad():
                        print("pred", Y_pred)
                        display_bounding_boxes(
                            Y_pred.to("cpu"), bounding_boxes.to("cpu"), images.to("cpu"), epoch_num=epoch_num+1)
                        end = time.time() 
                        elapsed_minutes = (end - start) / 60
                        time_to_complete_1step = elapsed_minutes / self.print_interval
                        remaining_epochs = self.total_num_of_epochs - epoch_num
                        remaining_steps = remaining_epochs * mini_batches_per_step - mini_batch_num
                        approx_remaining_time = time_to_complete_1step * remaining_steps
                        print(
                            f'elapsed time: {elapsed_minutes:.2f}m remaining: {approx_remaining_time:.2f}m loss: {loss:.2f} epoch: {epoch_num + 1}/{self.total_num_of_epochs} batch: {mini_batch_num + 1}/{mini_batches_per_step}')
                        start = time.time()

        print(self.model.to("cpu")(self.dev_dataset[0]["image"].reshape(1, 1, 266,266)))
model = Heart_BBox_Model()

m = model.train()

