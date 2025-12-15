import time

import numpy as np
import scipy as sp
import tensorly as tl
import tensorly.tenalg as tg
from scipy.spatial.distance import cdist


def tlpp_graph(s, k=50):
    n = len(s)
    w = np.zeros((n, n))
    for i in range(n):
        s[i, i] = s[i, i] / 2
        index_ = np.argsort(s[i])[-k:]
        w[i, index_] = s[i, index_]
        w[index_, i] = s[index_, i]
    return w


def class_graph(data, label):
    class_name = np.unique(label)
    t = 2
    w_list = []
    k = 15
    mean_list = []
    for c in class_name:
        indexes = np.where(label == c)
        samples_of_class = data[indexes, ...]
        samples_of_class = np.squeeze(samples_of_class)
        mean_list.append(samples_of_class.mean(0))
        n = len(samples_of_class)
        dist = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                dist[i, j] = np.linalg.norm(samples_of_class[i] - samples_of_class[j])
        dist = dist + dist.T
        s = np.exp(- dist / t)
        w, d = np.zeros((n, n)), np.zeros((n, n))

        for i in range(n):
            d[i, i] = sum(s[i, :])
        s = d - s

        for i in range(n):
            s[i, i] = s[i, i] / 2
            index_ = np.argsort(s[i])[-k:]
            w[i, index_] = s[i, index_]
            w[index_, i] = s[index_, i]

        w_list.append(w)

    l = len(mean_list)
    dist = np.zeros((l, l))
    for i in range(l):
        for j in range(i, l):
            dist[i, j] = np.linalg.norm(mean_list[i] - mean_list[j])
    dist = dist + dist.T
    b = np.exp(- dist / t)
    d = np.zeros((l, l))
    for i in range(n):
        d[i, i] = sum(b[i, :])
    b = d - b

    return w_list, b


def tlpp_matrix(Y, W):
    l = len(Y)
    left = np.zeros(np.dot(Y[0], Y[0].T).shape)
    right = left.copy()
    D = np.zeros((l, l))
    for i in range(l):
        for j in range(i + 1, l):
            if W[i][j] != 0:
                left = left + np.dot((Y[i] - Y[j]), (Y[i] - Y[j]).T) * W[i][j] * 2
    m = np.dot(Y[i], Y[i].T).shape[0]
    row_sums = np.sum(W, axis=1)
    D = np.diag(row_sums)
    for i in range(l):
        right = right + np.dot(Y[i], Y[i].T) * D[i][i]
    return left, right


def tlpp_matrix1(Y, w):
    l = len(Y)
    left = np.zeros(np.dot(Y[0], Y[0].T).shape)
    right = left.copy()
    D = np.zeros((l, l))
    w1 = np.triu(w, k=1)
    nonzero_indices = np.nonzero(w1)
    a = len(nonzero_indices[0])
    b = len(nonzero_indices[1])
    for i, j in zip(nonzero_indices[0], nonzero_indices[1]):
        left = left + np.dot((Y[i] - Y[j]), (Y[i] - Y[j]).T) * w1[i][j] * 2
    # for i in range(l):
    #     D[i, i] = sum(w[i, :])
    row_sums = np.sum(w, axis=1)
    D = np.diag(row_sums)
    for i in range(l):
        right = right + np.dot(Y[i], Y[i].T) * D[i][i]
    return left,right


def tlde_graph(s, label):
    k = 200
    k = 100
    n = len(s)
    w_intra, w_inter = np.zeros((n, n)), np.zeros((n, n))
    n = len(s)
    w = np.zeros((n, n))
    for i in range(n):
        s[i, i] = s[i, i] / 2
        index_ = np.argsort(s[i])[-k:]
        for temp in index_:
            if label[i] == label[temp]:
                w_intra[i, temp] = s[i, temp]
                w_intra[temp, i] = s[temp, i]

            if label[i] != label[temp]:
                w_inter[i, temp] = 1 - s[i, temp]
                w_inter[temp, i] = 1 - s[temp, i]
    # for i in range(n):
    #     s[i, i] = s[i, i] / 2
    #     index_ = np.argsort(s[i])[-n:]
    #     index_ = list(reversed(index_))
    #     for k in range(n):
    #         temp = index_[k]
    #         if k < k1 and label[i] == label[temp]:
    #             w_intra[i, temp] = s[i, temp]
    #             w_intra[temp, i] = s[temp, i]
    #         elif k < k2 and label[i] != label[temp]:
    #             w_inter[i, temp] = 1-s[i, temp]
    #             w_inter[temp, i] = s[temp, i]
    W = w_intra - w_inter
    return w_intra, w_inter


def tlde_matrix(Y, W):
    l = len(Y)
    left = np.zeros(np.dot(Y[0], Y[0].T).shape)
    right = left.copy()
    D = np.zeros((l, l))
    for i in range(l):
        for j in range(i + 1, l):
            if W[i][j] != 0:
                left = left + np.dot((Y[i] - Y[j]), (Y[i] - Y[j]).T) * W[i][j] * 2
    m = np.dot(Y[i], Y[i].T).shape[0]
    for i in range(l):
        D[i, i] = sum(W[i, :])
    for i in range(l):
        right = right + np.dot(Y[i], Y[i].T) * D[i][i]
    # right = np.eye(m)
    return left, right


def contractor(X, w_u, modes, n):
    temp = X.copy()
    for w, mode in zip(w_u, modes):
        temp = tg.mode_dot(temp, w, mode=mode)
    return tl.unfold(temp, n)


def tlda(y, train_label):
    within_class_scatter = np.zeros(np.dot(y[0], y[0].T).shape)
    between_class_scatter = np.zeros(np.dot(y[0], y[0].T).shape)
    class_name = np.unique(train_label)
    y = np.asarray(y)
    overall_mean = y.mean(0)
    for c in class_name:
        indexes = np.where(train_label == c)
        samples_of_class = y[indexes, ...]
        samples_of_class = np.squeeze(samples_of_class)
        class_mean = samples_of_class.mean(0)
        diff = class_mean - overall_mean
        between_class_scatter = between_class_scatter + len(indexes[0]) * diff @ diff.T
        for j in range(len(indexes[0])):
            diff = y[indexes[0][j]] - class_mean
            within_class_scatter = within_class_scatter + diff @ diff.T
    return between_class_scatter, within_class_scatter


def tpca(y):
    y = np.asarray(y)
    var = np.zeros(np.dot(y[0], y[0].T).shape)
    l = y.shape[0]
    overall_mean = y.mean(0)
    for j in range(l):
        diff = y[j] - overall_mean
        var += diff @ diff.T
    right = np.eye((len(var)))
    return var,right


