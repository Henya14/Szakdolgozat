import json
import logging
import os
import time
from typing import List

import numpy as np
import torch
import matplotlib
from datasources import Datasource

from mri_dataset import MRIDataset
matplotlib.use("agg")
from matplotlib import image, patches
from matplotlib import pyplot as plt
from torch import nn
from torch.functional import Tensor
from torch.utils.data import DataLoader

import constants
import normalisers
from bounding_box_converters import (convert_yolo_to_coco,
                                     convert_yolo_to_pascal)
from bounding_box_utils import intersection_over_union
from dataset_initialisers import init_stacom2019_datasets, init_stacom_miccai_dataset, init_whole_miccai2017_dataset, sort_miccai2017_files_by_loss, sort_miccai_files_by_committee
from resnet_custom import CustomResNet
from vgg_custom import CustomVGG

logging.basicConfig(format='[%(asctime)-15s]: %(message)s')

log = logging.getLogger(__name__)


def save_bounding_boxes(pred_bboxes: Tensor, actual_bboxes: Tensor, images: Tensor, epoch_num, loss, id, save_dir = "output", IOUs=None):
    number_of_images = images.size()[0]
    rows = max(int(number_of_images / 4), 1)
    cols = int(number_of_images / (rows)) + 1

    fig = plt.figure(figsize=(cols, rows))

    for i in range(number_of_images):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.set_axis_off()
        if IOUs:
            ax.set_title(f'{(IOUs[i]*100):.2f}%')
        plt.imshow(images[i, :, :, :].reshape(constants.NN_IMAGE_INPUT_SIZE,
                   constants.NN_IMAGE_INPUT_SIZE), cmap=plt.get_cmap('gray'), interpolation="nearest")
        pred_bbox = pred_bboxes[i, :]
        #pred_bbox = normalisers.denormalize_bbox(pred_bboxes[i, :])
        pred_bbox = convert_yolo_to_coco(pred_bbox)
        #actual_bbox = normalisers.denormalize_bbox(actual_bboxes[i, :])
        actual_bbox = actual_bboxes[i, :]
        actual_bbox = convert_yolo_to_coco(actual_bbox)
        denormalized_pred_bbox = normalisers.denormalize_bbox(pred_bbox)
        denormalized_actual_bbox = normalisers.denormalize_bbox(actual_bbox)
        ax.add_patch(patches.Rectangle((denormalized_actual_bbox[0], denormalized_actual_bbox[1]), width=denormalized_actual_bbox[2],
                                       height=denormalized_actual_bbox[3], edgecolor="g", facecolor='none', linewidth=0.2))
        ax.add_patch(patches.Rectangle((denormalized_pred_bbox[0], denormalized_pred_bbox[1]), width=denormalized_pred_bbox[2],
                                       height=denormalized_pred_bbox[3], edgecolor="r", facecolor='none', linewidth=0.2))
    #figure = plt.gcf()
    #figure.set_size_inches(8, 6)
    #plt.savefig(f'output/output_epoch{str(epoch_num).zfill(5)}_{time.time()}.png', dpi = 200)
    if(not os.path.exists(save_dir)):
        os.mkdir(save_dir)
    loss = f'{loss:.5f}'
    fig.tight_layout()
    # log.error(os.path.join(
    #    save_dir, f'output_{id}_e{str(epoch_num).zfill(0)}_l_{loss}.png'))
    plt.savefig(os.path.join(
        save_dir, f'output_{id}_e{str(epoch_num).zfill(0)}_l_{loss}.png'), dpi=2000)
    plt.close()


class HeartBBoxNeuralNetwork():
    def __init__(self, id, use_gpu=True, freeze_width_height=False, freeze_center_point=False, include_miccai_files: List[str] = None) -> None:
        self.id = id
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and use_gpu else "cpu")
        self.batch_size = 20
        self.total_num_of_epochs = 3000
        self.learning_rate = 0.001
        self.momentum = 0.9
        #self.model = CustomVGG().to(self.device)
        self.model = CustomResNet().to(self.device)
        self.parameter_list_len = len(list(self.model.parameters()))
        self.freeze_width_height = freeze_width_height
        self.freeze_center_point = freeze_center_point
        #self.loss_function = nn.HuberLoss(delta=0.5)
        self.loss_function = nn.MSELoss()
        # self.optimizer = torch.optim.Adam(
        #    self.model.parameters(), lr=self.learning_rate)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=self.learning_rate, momentum=self.momentum)
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=200)
        #self.print_interval = 40
        self.batch_bounding_box_output_interval = 50
        self.save_interval = 50
        self.model_save_dir = "model"
        self.train_end_save_file_name = f'end_of_training_model_{self.id}.pt'
        self.losses = []
        self.training_set_accuracies = []
        self.dev_set_accuracies = []
        self.test_set_accuracies = []
        self.init_data_with_included_files(
            include_miccai_files=include_miccai_files) if include_miccai_files else self.init_data()
        self.last_checkpoint_file_name = None

    def init_data(self, init_miccai2017_crossvalidation_dataset = False):
        if init_miccai2017_crossvalidation_dataset:
            self.test_dataset = init_whole_miccai2017_dataset()
        else:
            self.train_dataset, self.dev_dataset, self.test_dataset = init_stacom2019_datasets()
        self.init_data_loaders()

    def init_data_loaders(self, shuffle=True):
        self.train_data_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=shuffle) if self.train_dataset else None
        self.dev_data_loader = DataLoader(
            self.dev_dataset, batch_size=self.batch_size, shuffle=shuffle) if self.dev_dataset else None
        self.test_data_loader = DataLoader(
            self.test_dataset, batch_size=self.batch_size, shuffle=shuffle) if self.test_dataset else None

    def init_data_with_included_files(self, include_miccai_files):
        self.train_dataset, self.dev_dataset, self.test_dataset = init_stacom_miccai_dataset(
            include_miccai_files)
        self.init_data_loaders()

    def accuracy(self, Y_pred, Y):
        iou_sum = 0
        num_of_samples = Y_pred.size()[0]
        for i in range(num_of_samples):
            iou_sum += intersection_over_union(Y_pred[i, :], Y[i, :])
        return (iou_sum / num_of_samples) * 100

    def train(self, should_freeze=False):
        self.model.train()
        log.error("Training started")
        if(not os.path.exists(self.model_save_dir)):
            os.mkdir(self.model_save_dir)

        Y_pred = None
        bounding_boxes = None
        images = None
        loss = None

        for pg in self.optimizer.param_groups:
            pg["lr"] = 0.001

        if(should_freeze):
            for index, p in enumerate(self.model.parameters()):
                if p.size()[0] == 512:
                    break
                p.requires_grad = False

        for epoch_num in range(self.total_num_of_epochs):
            start = time.time()
            for mini_batch_num, data in enumerate(self.train_data_loader):
                bounding_boxes = (data["boundingbox"]).to(self.device)

                images = (data["image"]).to(self.device)
                self.optimizer.zero_grad()
                Y_pred = self.model(images)
                loss = self.loss_function(Y_pred, bounding_boxes)
                loss.backward()
                if(self.freeze_width_height or self.freeze_center_point):
                    for index, p in enumerate(self.model.parameters()):
                        # Selects the last layers weight and bias
                        if(index >= self.parameter_list_len - 2):
                            # sets the last two elements' grad to zero
                            with torch.no_grad():
                                if self.freeze_width_height:
                                    p.grad[2:4].fill_(0)
                                if self.freeze_center_point:
                                    p.grad[0:2].fill_(0)
                self.optimizer.step()

            with torch.no_grad():
                self.model.eval()
                dev_set_accuracy = None
                training_set_accuracy = None
                test_set_accuracy = None
                if (epoch_num + 1) % self.save_interval == 0:
                    dev_set_accuracy = self.get_dev_set_accuracy(
                        epoch_num + 1).item() if self.dev_data_loader else 0
                    self.dev_set_accuracies.append(dev_set_accuracy)

                    training_set_accuracy = self.get_training_set_accuracy().item()
                    self.training_set_accuracies.append(training_set_accuracy)

                    test_set_accuracy = self.get_test_set_accuracy().item()
                    self.test_set_accuracies.append(test_set_accuracy)
                    
                    self.checkpoint(epoch_num + 1, loss.item(),
                                    training_set_accuracy=training_set_accuracy, dev_set_accuracy=dev_set_accuracy, test_set_accuracy=test_set_accuracy)
                if(epoch_num + 1) % self.batch_bounding_box_output_interval == 0:
                    save_bounding_boxes(
                        pred_bboxes=Y_pred.to("cpu"), actual_bboxes=bounding_boxes.to("cpu"), images=images.to("cpu"), epoch_num=epoch_num+1, loss=loss.item(), id=self.id)

                IOU, _ = self.calculate_IOU(
                    Y_pred.to("cpu"), bounding_boxes.to("cpu"))
                last_batch_accuracy = (IOU / Y_pred.to("cpu").size()[0]) * 100
                log.error(f'predicted boxes {Y_pred}')

                end = time.time()
                elapsed_minutes = (end - start) / 60
                remaining_epochs = self.total_num_of_epochs - epoch_num - 1
                approx_remaining_time = elapsed_minutes * remaining_epochs
                self.losses.append(loss.item())
                log.error(
                    f'elapsed time: {elapsed_minutes:.2f}m remaining: {approx_remaining_time:.2f}m epoch: {epoch_num + 1}/{self.total_num_of_epochs}')
                log.error(
                    f'loss: {loss:.5f} last batch accuracy: {last_batch_accuracy:.2f}% ')
                if dev_set_accuracy:
                    log.error(f'dev set accuracy: {dev_set_accuracy:.2f}%')
                if training_set_accuracy:
                    log.error(
                        f'training set accuracy: {training_set_accuracy:.2f}%')
                if test_set_accuracy:
                    log.error(f'test set accuracy: {test_set_accuracy}')
                self.model.train()
            self.lr_scheduler.step()
            with torch.no_grad():
                log.error(f'learning rate: {self.lr_scheduler.get_last_lr()}')
                log.error(f'training data set size: {len(self.train_dataset)}')
        with torch.no_grad():
            self.model.eval()
            self.save(self.train_end_save_file_name)
            self.checkpoint("final", loss.item(), training_set_accuracy=self.get_training_set_accuracy(),
                            dev_set_accuracy=self.get_dev_set_accuracy()  if self.dev_data_loader else 0, test_set_accuracy=self.get_test_set_accuracy())
            self.model.train()
        log.error("Training ended")

    def save(self, file_name):
        torch.save(self.model.state_dict(), os.path.join(
            self.model_save_dir, file_name))

    def load(self, file_name):
        self.model.load_state_dict(torch.load(
            os.path.join(self.model_save_dir, file_name), map_location=self.device))
        self.model.eval()

    def checkpoint(self, epoch, loss, training_set_accuracy, dev_set_accuracy, test_set_accuracy):
        checkpoint_file_name = self.get_checkpoint_file_name(epoch, training_set_accuracy=training_set_accuracy, dev_set_accuracy=dev_set_accuracy, test_set_accuracy=test_set_accuracy)
        torch.save({
            "epoch": epoch,
            "loss": loss,
            "dev_set_accuracy": dev_set_accuracy,
            "train_set_accuracy": training_set_accuracy,
            "test_set_accuracy": test_set_accuracy,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict()
        }, os.path.join(self.model_save_dir, checkpoint_file_name))
        self.last_checkpoint_file_name = checkpoint_file_name

    def get_checkpoint_file_name(self, epoch, training_set_accuracy, dev_set_accuracy, test_set_accuracy):
        training_set_accuracy = f'{training_set_accuracy:.2f}'
        dev_set_accuracy = f'{dev_set_accuracy:.2f}'
        test_set_accuracy = f'{test_set_accuracy:.2f}'
        return f'checkpoint_{self.id}_epoch_{str(epoch).zfill(5)}_t{training_set_accuracy}_d{dev_set_accuracy}_test{test_set_accuracy}.tar'

    def load_checkpoint(self, file_name):
        checkpoint = torch.load(os.path.join(
            self.model_save_dir, file_name), map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.model.train()

    def get_training_set_accuracy(self):
        total_IOU = self.calculate_IOU_on_dataset(self.train_data_loader)
        return (total_IOU / len(self.train_dataset)) * 100

    def get_dev_set_accuracy(self, epoch_num=0):
        total_IOU = self.calculate_IOU_on_dataset(
            self.dev_data_loader)
        return (total_IOU / len(self.dev_dataset)) * 100

    def get_test_set_accuracy(self):
        total_IOU = self.calculate_IOU_on_dataset(self.test_data_loader)
        return (total_IOU / len(self.test_dataset)) * 100

    def calculate_IOU_on_dataset(self, data_loader: DataLoader, should_save_bounding_boxes: bool = False, epoch_num=0):
        total_IOU = 0
        for mini_batch_num, data in enumerate(data_loader):
            bounding_boxes = (data["boundingbox"]).to(self.device)
            images = (data["image"]).to(self.device)
            Y_pred = self.model(images)
            IOU, IOUs = self.calculate_IOU(
                Y_pred.to("cpu"), bounding_boxes.to("cpu"))
            if should_save_bounding_boxes:
                save_bounding_boxes(pred_bboxes=Y_pred.to("cpu"), actual_bboxes=bounding_boxes.to("cpu"), images=images.to(
                    "cpu"), epoch_num=epoch_num, loss=0, id=f'dev_set_acc_{mini_batch_num}', IOUs=IOUs)
            #save_bounding_boxes(pred_bboxes=Y_pred.to("cpu"), actual_bboxes=bounding_boxes.to("cpu"), images=images.to("cpu"), epoch_num=0, loss="train", id=mini_batch_num)
            total_IOU += IOU
        return total_IOU

    def mutogatnivalo(self, data_loader, id):
        self.model.eval()
        with torch.no_grad():
            for mini_batch_num, data in enumerate(data_loader):
                bounding_boxes = (data["boundingbox"]).to(self.device)
                images = (data["image"]).to(self.device)
                Y_pred = self.model(images)
                IOU, IOUs = self.calculate_IOU(
                    Y_pred.to("cpu"), bounding_boxes.to("cpu"))
                save_bounding_boxes(pred_bboxes=Y_pred.to("cpu"), actual_bboxes=bounding_boxes.to("cpu"), images=images.to(
                    "cpu"), epoch_num=0, loss=0, id=f'{id}_{mini_batch_num}',save_dir=os.path.join("output", id) , IOUs=IOUs)

    def calculate_IOU(self, predicted_bboxes, actual_bboxes):
        total_IOU_value = 0.0
        IOUs = []
        for i in range(actual_bboxes.size()[0]):
            IOU = intersection_over_union(
                convert_yolo_to_pascal(predicted_bboxes[i]), convert_yolo_to_pascal(actual_bboxes[i]))
            total_IOU_value += IOU
            IOUs.append(IOU)
        return total_IOU_value, IOUs

    def get_losses(self):
        return self.losses

    def get_dev_set_accuracies(self):
        return self.dev_set_accuracies

    def get_test_set_accuracies(self):
        return self.test_set_accuracies
        
    def get_training_set_accuracies(self):
        return self.training_set_accuracies

    def get_train_data_loader(self):
        return self.train_data_loader
    
    def get_dev_data_loader(self):
        return self.dev_data_loader
    
    def get_test_data_loader(self):
        return self.test_data_loader

    def set_test_dataset(self, test_dataset):
        self.test_dataset =  test_dataset
    def get_test_dataset(self):
        return self.test_dataset
    def get_train_dataset(self):
        return self.train_dataset
    def set_test_data_loader(self, test_data_loader):
        self.test_data_loader =  test_data_loader

    def get_model(self):
        return self.model
    def get_last_checkpoint_file_name(self):
        return self.last_checkpoint_file_name
    def get_device(self):
        return self.device
    def get_id(self):
        return self.id


def get_model_id(iter_count):
    return f'RESNET_TRANSFER_LEARNING_ITER_{iter_count}'

def init_included_files(count_of_miccai_files_to_include): 
    model = HeartBBoxNeuralNetwork(
            "", use_gpu=True)
    model.load_checkpoint("checkpoint_RESNET_POINT_FREEZE_epoch_01075_t93.57_d85.49_test88.72.tar")
    sorted_files = sort_miccai2017_files_by_loss(model.get_model(), model.get_device())
    return list(map(lambda x: x["file_name"], sorted_files[0:count_of_miccai_files_to_include]))

def run_iterative_transfer_learning():
    iter_count = 0
    count_of_miccai_files_to_include = 20
    
    test_set_accuracy = 0
    included_files = init_included_files(count_of_miccai_files_to_include)

    while test_set_accuracy < 85 and iter_count < 10:
        MODEL_ID =  get_model_id(iter_count)

        model = HeartBBoxNeuralNetwork(
            MODEL_ID, use_gpu=True, include_miccai_files=included_files)

        last_checkpoint_file_name = model.get_last_checkpoint_file_name() or "checkpoint_RESNET_POINT_FREEZE_epoch_01075_t93.57_d85.49_test88.72.tar"
        model.load_checkpoint(last_checkpoint_file_name)


        save_included_files_to_file(included_files)

        model.train(should_freeze=True)
        test_set_accuracy = model.get_test_set_accuracy().item()
        iter_count = iter_count + 1
        
        save_training_info_of_model_to_file(model)

        sorted_files = sort_miccai2017_files_by_loss(model.get_model(), model.get_device(), skip_files=included_files)
        included_files.extend(list(map(lambda x: x["file_name"], sorted_files[0:count_of_miccai_files_to_include])))

def save_included_files_to_file(included_files):
    included_miccai_files_json_file = open("included_miccai_files.json", "w")
    json.dump(included_files, included_miccai_files_json_file)
    included_miccai_files_json_file.close()

def save_training_info_of_model_to_file(model: HeartBBoxNeuralNetwork, saveDirectory = ""):
    file = open(os.path.join(os.path.join("results", saveDirectory, f'{model.get_id()}_results.txt')), "w")
    data = {
            "losses": model.get_losses(),
            "test_set_accuracies": model.get_test_set_accuracies(),
            "training_set_accuracies": model.get_training_set_accuracies()
        }
    json.dump(data, file)
    file.close()

def init_included_files_query_by_committee(count_of_miccai_files_to_include): 
    model1 = HeartBBoxNeuralNetwork(
            "", use_gpu=True)
    model1.load_checkpoint("checkpoint_RESNET_POINT_FREEZE_epoch_01075_t93.57_d85.49_test88.72.tar")

    model2 = HeartBBoxNeuralNetwork(
            "", use_gpu=True)
    model2.load_checkpoint("checkpoint_ResNetSecondModel_epoch_01350_t91.68_d80.46_test75.52.tar")
    with torch.no_grad():
        sorted_files = sort_miccai_files_by_committee(committeeMember1=model1.get_model(), committeeMember2=model2.get_model(), device=model1.get_device())
    return list(map(lambda x: x["file_name"], sorted_files[0:count_of_miccai_files_to_include]))


def get_model_id_for_query_by_committee_id(iter_count, member_index):
    return f'ResNetCommitteeMember{str(member_index).zfill(3)}_iter{iter_count}'

qbCResultsDirectory = "ResNetQbCTransferLearningWithFreezeTargetAndSourceDomain"
def run_iterative_transfer_learning_with_query_by_committee():

    iter_count = 0
    count_of_miccai_files_to_include = 20
    
    test_set_accuracy = 0
    included_files = init_included_files_query_by_committee(count_of_miccai_files_to_include)

    while test_set_accuracy < 85 and iter_count < 10:
        model1Id = get_model_id_for_query_by_committee_id(iter_count, 1)
        model1 =  HeartBBoxNeuralNetwork(
                model1Id, use_gpu=True, include_miccai_files=included_files)
        model1_last_checkpoint_file_name = model1.get_last_checkpoint_file_name() or "checkpoint_RESNET_POINT_FREEZE_epoch_01075_t93.57_d85.49_test88.72.tar"
        model1.load_checkpoint(model1_last_checkpoint_file_name)
        
        model2Id = get_model_id_for_query_by_committee_id(iter_count, 2)
        model2 = HeartBBoxNeuralNetwork(
                model2Id, use_gpu=True, include_miccai_files=included_files)
        model2_last_checkpoint_file_name = model2.get_last_checkpoint_file_name() or "checkpoint_ResNetSecondModel_epoch_01350_t91.68_d80.46_test75.52.tar"
        model2.load_checkpoint(model2_last_checkpoint_file_name)

        save_included_files_to_file(included_files)

        model1.train(should_freeze=True)
        with torch.no_grad():
            save_training_info_of_model_to_file(model1, qbCResultsDirectory)

        model2.train(should_freeze=True)
        with torch.no_grad():
            model1.get_model().eval()
            model2.get_model().eval()
            save_training_info_of_model_to_file(model2, qbCResultsDirectory)
            test_set_accuracy = (model1.get_test_set_accuracy().item() +  model2.get_test_set_accuracy().item()) / 2
            log.error(f"Test set accuracy: {test_set_accuracy}")


        iter_count = iter_count + 1
        with torch.no_grad():
            sorted_files = sort_miccai_files_by_committee(committeeMember1=model1.get_model(), committeeMember2=model2.get_model(), device=model1.get_device(), skip_files=included_files)
            included_files.extend(list(map(lambda x: x["file_name"], sorted_files[0:count_of_miccai_files_to_include])))
    
def print_accuracy_on_datasets(skip_miccai_files_from_test_set, checkpoint_file_name):
    with torch.no_grad():
        model = HeartBBoxNeuralNetwork("")
        
        model.load_checkpoint(checkpoint_file_name)
        model.get_model().eval()
        log.error(f"STACOM 2019 train set accuracy: {model.get_training_set_accuracy()}" )
        log.error(f"STACOM 2019 dev set accuracy: {model.get_dev_set_accuracy()}")
        log.error(f"STACOM 2019 test set accuracy: {model.get_test_set_accuracy()}" )

        dataset = MRIDataset(Datasource.MICCAI2017, use_augmentation=False, use_normalization=False, use_equalization=True, skip_files=skip_miccai_files_from_test_set)
        model.set_test_dataset(dataset)

        test_data_loader = DataLoader(dataset,batch_size=10, shuffle=False)
        model.set_test_data_loader(test_data_loader)

        log.error(f"{len(model.get_test_dataset())} test data. Miccai2017 accuracy: {model.get_test_set_accuracy()}", )

#file = open("included_miccai_files_iterative_target_only.json")
#included_miccai_files = json.load(file)
#file.close()
#print_accuracy_on_datasets(skip_miccai_files_from_test_set=included_miccai_files, checkpoint_file_name="checkpoint_KLdiv_Source_Target_epoch_02900_t94.35_d0.00_test79.68.tar")

def run_kl_training():
    file = open("included_miccai_files_KL_div.json", "r")
    included_files = json.load(file)
    file.close()

    model = HeartBBoxNeuralNetwork("KLdiv_Source_Target", include_miccai_files=included_files)
    model.load_checkpoint("checkpoint_RESNET_POINT_FREEZE_epoch_01075_t93.57_d85.49_test88.72.tar")
    model.train(True)
    save_training_info_of_model_to_file(model)

def mutogatnivalo():
    file = open("included_miccai_files_QbC_no_freeze.json")
    included_miccai_files = json.load(file)
    file.close()
    
    model = HeartBBoxNeuralNetwork("asd", use_gpu=True)
    model.load_checkpoint(os.path.join("old_models", "ResNetQbCNoFreeze", "checkpoint_ResNetCommitteeMember001_iter8_epoch_00350_t84.93_d0.00_test83.40.tar"))

    dataset = MRIDataset(Datasource.MICCAI2017, use_augmentation=False, use_normalization=False, use_equalization=True, skip_files=included_miccai_files)
    model.set_test_dataset(dataset)
    test_data_loader = DataLoader(dataset,batch_size=10, shuffle=False)
    model.set_test_data_loader(test_data_loader)
    
    model.mutogatnivalo(model.get_test_data_loader(), "RESNET_TRANSFER_83_40_MICCAI")

mutogatnivalo()