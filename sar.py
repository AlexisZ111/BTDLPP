import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL.Image import Image



def get_label(new_truth):
    label = np.zeros([new_truth.shape[0], new_truth.shape[1]])
    for i in range(new_truth.shape[0]):
        for j in range(new_truth.shape[1]):
            if (new_truth[i][j] == np.array([0, 0, 255])).all():  # 水域 *
                label[i][j] = 1
            elif (new_truth[i][j] == np.array([139, 0, 0])).all():  # 裸地*
                label[i][j] = 2
            elif (new_truth[i][j] == np.array([83, 134, 139])).all():  # 道路*
                label[i][j] = 3
            elif (new_truth[i][j] == np.array([255, 0, 0])).all():  # 工业区*
                label[i][j] = 4
            elif (new_truth[i][j] == np.array([0, 255, 0])).all():  # 林草地*
                label[i][j] = 5
            elif (new_truth[i][j] == np.array([205, 173, 0])).all():  # 住宅区*
                label[i][j] = 6
            elif (new_truth[i][j] == np.array([139, 105, 20])).all():  # 种植地*
                label[i][j] = 7
            elif (new_truth[i][j] == np.array([0, 139, 139])).all():  # 养殖场*
                label[i][j] = 8
            elif (new_truth[i][j] == np.array([178, 34, 34])).all():  # 其他
                label[i][j] = 9

    return label


def wanning_1_3_5():
    im = cv2.imread(r"../data/sar/wanning_1_C_003_005_.tif")
    c = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    c = c[:, :, 0]
    c = cv2.resize(c, (512, 512))

    rgb = cv2.imread(r"../data/sar/wanning_1_S_003_005_.tif")
    s = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    s = s[:, :, 0]

    rgb = cv2.imread(r"../data/sar/wanning_1_Ka_003_005_.tif")
    ka = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    ka = ka[:, :, 0]
    ka = cv2.resize(ka, (512, 512))

    rgb = cv2.imread(r"../data/sar/wanning_1_X_003_005_.tif")
    x = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    x = x[:, :, 0]
    x = cv2.resize(x, (512, 512))

    rgb = cv2.imread(r"../data/sar/wanning_1_label_003_005_(2).png")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    rgb = rgb[::2, ::2, :]
    rgb = rgb[11:491,7:487,:]
    tensor = np.zeros((480, 480, 4))
    tensor[:, :, 0] = c[:480, :480]
    tensor[:, :, 1] = s[2:482,:480]
    tensor[:, :, 2] = ka[8:488, 7:487]
    tensor[:, :, 3] = x[:480, :480]
    rgb = rgb
    test = tensor[10:410, 60:460, :]
    label = get_label(rgb)
    return tensor, label

