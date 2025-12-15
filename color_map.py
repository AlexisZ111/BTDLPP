import cv2
import numpy as np
import scipy
from matplotlib import pyplot as plt
from sar import sheyang_3_10_3, wanning_1_3_1
from sklearn.metrics import accuracy_score, adjusted_rand_score, cohen_kappa_score, confusion_matrix


def colorlabel(label):
    if label == 1:
        color = [0, 0, 255]
    elif label == 2:  # 裸地*
        color = [139, 0, 0]
    elif label == 3:  # 裸地*
        color = [83, 134, 139]
    elif label == 4:  # 裸地*
        color = [255, 0, 0]
    elif label == 5:  # 裸地*
        color = [0, 255, 0]
    elif label == 6:  # 裸地*
        color = [205, 173, 0]
    elif label == 7:  # 裸地*
        color = [139, 105, 20]
    elif label == 8:  # 裸地*
        color = [0, 139, 139]
    elif label == 9:
        color = [178, 34, 34]
    else:
        color = [0, 0, 0]
    return color

def evaluation(y_true, y_pred):
    oa = accuracy_score(y_true, y_pred)
    aa = adjusted_rand_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    class_accuracy = []
    for i in range(len(cm)):
        true_positive = cm[i, i]
        total_samples_in_class = np.sum(cm[i, :])
        accuracy = true_positive / total_samples_in_class
        class_accuracy.append(round(accuracy, 4))
    # 输出每一类的精度
    # print(round(oa, 4), round(aa, 4), round(kappa, 4), class_accuracy)
    return round(oa, 4), round(aa, 4), round(kappa, 4), class_accuracy


# pred = np.load("./final_result/sheyang/Single_band/C/0.6438.npy")
# pred = np.load("./final_result/Area5_0801/new1_0.9809.npy")
pred = np.load("../major/deeplearning/sheyang/3DCNN_10.0%_0.984.npy")
pred = pred.astype(int)
pred = np.array(pred)
classification_map = pred.reshape(480,480)
# classification_map = pred.reshape(463,463)
M,N = classification_map.shape
rgb_map = np.zeros((M, N, 3), dtype=np.uint8)
for i in range(M):
    for j in range(N):
        label = classification_map[i, j]
        rgb_map[i, j] = colorlabel(label)


plt.imshow(rgb_map)
plt.show()
