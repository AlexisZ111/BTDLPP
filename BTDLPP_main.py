import os
import random
import sys
import time
import numpy as np

from classification import classifier, evaluation
from tensor_correct import Patch, get_ProjectionMatrix, dimension_reduction, dist
from sar import wanning_1_3_5
from glcm import calu_glcm
from multiband_corr import compute_similarity_matrix
from sample_distance import *


def cal_pairwise_dist(x):
    '''计算pairwise 距离, x是matrix
    (a-b)^2 = a^2 + b^2 - 2*a*b
    '''
    sum_x = np.sum(np.square(x), 1)
    dist = np.add(np.add(-2 * np.dot(x, x.T), sum_x).T, sum_x)
    # 返回任意两个点之间距离的平方
    return dist

# 控制台输出记录到文件
class Logger(object):
    def __init__(self, file_name="Default.log", stream=sys.stdout):
        self.terminal = stream
        self.log = open(file_name, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass




dim = 4
data_list, label_list, cov_list = [], [], []

pixel_list = []
im, label = wanning_1_3_5()

im = im[::, ::, :]
label = label[::, ::]
im1 = im[:, :, 0]
im2 = im[:, :, 1]
im3 = im[:, :, 2]
im4 = im[:, :, 3]
multiband_pho = compute_similarity_matrix(im, 'MI')
feature3 = calu_glcm(img=im3)
feature1 = calu_glcm(img=im1)
feature2 = calu_glcm(img=im2)
feature4 = calu_glcm(img=im4)
feature = np.stack((feature1, feature2, feature3, feature4), axis=3).transpose(1, 2, 3, 0)
data = feature

PATCH_SIZE = 17
data_list = []
label_list = []
vector = []
for i in range(int((PATCH_SIZE - 1) / 2), label.shape[0] - 1 - int((PATCH_SIZE - 1) / 2)):
    for j in range(int((PATCH_SIZE - 1) / 2), label.shape[1] - 1 - int((PATCH_SIZE - 1) / 2)):
        if label[i][j] != 0:
            cut_patch = Patch(data, i, j, PATCH_SIZE)
            data_list.append(cut_patch)
            label_list.append(label[i][j])

data_list = np.asarray(data_list)
class_name = np.unique(label_list)
class_num = len(class_name)


iter_num = 1
random.seed(42)
for iter in range(iter_num):
    X_train, train_label, X_test, test_label = [], [], [], []
    for i in range(len(class_name)):
        idx = (label_list == class_name[i])
        temp_data = data_list[idx]
        sample_list = [i for i in range(len(temp_data))]
        sample_num = int(0.10 * len(sample_list))
        train_idx = random.sample(sample_list, sample_num)
        for m in train_idx:
            X_train.append(temp_data[m])
        train_label += [class_name[i]] * sample_num
        test_idx = np.setdiff1d(range(len(temp_data)), train_idx)
        for m in test_idx:
            X_test.append(temp_data[m])
        test_label += [class_name[i]] * (len(temp_data) - sample_num)
    test_label = np.array(test_label)
    X_train = np.asarray(X_train)
    x_flatten = X_train.reshape(X_train.shape[0],
                                X_train.shape[1] * X_train.shape[2] * X_train.shape[3] * X_train.shape[4])

    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)
    x_all = np.asarray(data_list)

    s = dist(X_train)

    newshape = [1, 1, 4, 8]
    oldshape = [PATCH_SIZE, PATCH_SIZE, 4, 9]

    name = './final_result/wanning/BTDLPP_'
    u = get_ProjectionMatrix(X_train, train_label, newshape, oldshape, "BTDLPP", 20, s, multiband_pho, lambda41=0,
                             lambda42=24)
    x_train, x_test = dimension_reduction(X_train, x_all, u)
    classifier(x_train, train_label, x_test, label_list, k=30, area=name, save=True)
