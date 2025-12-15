import numpy as np
import scipy as sp
import tensorly as tl
import tensorly.tenalg as tg
from tensor_matrix import tlda, tpca



def Patch(data, H, W, PATCH_SIZE):
    height_slice = slice(H - int((PATCH_SIZE - 1) / 2), H + int((PATCH_SIZE - 1) / 2) + 1)
    width_slice = slice(W - int((PATCH_SIZE - 1) / 2), W + int((PATCH_SIZE - 1) / 2) + 1)
    patch = data[height_slice, width_slice, ...]
    return np.asarray(patch)


def cal_pairwise_dist(x):
    '''计算pairwise 距离, x是matrix
    (a-b)^2 = a^2 + b^2 - 2*a*b
    '''
    sum_x = np.sum(np.square(x), 1)
    dist = np.add(np.add(-2 * np.dot(x, x.T), sum_x).T, sum_x)
    # 返回任意两个点之间距离的平方
    return dist


def dist(x):
    k = 5
    n = len(x)
    s = np.zeros((n, n))
    w = np.zeros((n, n))
    d = np.zeros((n, n))
    x_flatten = x.reshape(x.shape[0], -1)
    dist = cal_pairwise_dist(x_flatten)
    t = 0.01 * np.max(dist)
    s = np.exp(-dist / t)
    for i in range(n):
        s[i, i] = s[i, i] / 2
        index_ = np.argsort(s[i])[-k:]
        w[i, index_] = s[i, index_]
        w[index_, i] = s[index_, i]
    return w


global flag


def tlpp(Y, w):
    l = len(Y)
    left = np.zeros(np.dot(Y[0], Y[0].T).shape)
    right = np.zeros(np.dot(Y[0], Y[0].T).shape)
    w1 = np.triu(w, k=1)
    nonzero_indices = np.nonzero(w1)
    for i, j in zip(nonzero_indices[0], nonzero_indices[1]):
        left = left + np.dot((Y[i] - Y[j]), (Y[i] - Y[j]).T) * w1[i][j] * 2
    row_sums = np.sum(w, axis=1)
    D = np.diag(row_sums)
    for i in range(l):
        right = right + np.dot(Y[i], Y[i].T) * D[i][i]
    return left, right


def getvalvec(left, right, n_dims):
    eig_val, eig_vec = sp.linalg.eig(left, right)  # np.linalg.pinv(right),left))
    sort_index_ = np.argsort(np.abs(eig_val))
    eig_val = eig_val[sort_index_]
    j = 0
    while eig_val[j] < 1e-10:
        j += 1
    sort_index_ = sort_index_[j:j + n_dims]
    eig_val_picked = eig_val[j:j + n_dims]
    eig_vec_picked = eig_vec[:, sort_index_]
    newu1 = eig_vec_picked
    lie = newu1.shape[1]
    for i in range(lie):
        newu1[:, i] = newu1[:, i] / np.linalg.norm(newu1[:, i])
    mat = newu1.real.T
    return mat


def contractor(X, w_u, modes, n):
    """
       功能：逐个n模积
    """
    temp = X.copy()
    for w, mode in zip(w_u, modes):
        temp = tg.mode_dot(temp, w, mode=mode)
    return tl.unfold(temp, n)


def get_ProjectionMatrix(X_train, train_label, newshape, oldshape, mode, lamda=None, w=None, multiband_pho=0, lambda41=1, lambda42=1, lambda40='none'):
    """
    功能：求解投影矩阵
    """
    if lambda40=="none":
        lambda40 = lamda
    dims = len(oldshape)
    u_list = []
    for n in range(dims):
        u = np.eye(newshape[n], oldshape[n])
        u_list.append(u.astype(np.float64))
    t_max = 20
    l = len(X_train)

    for t in range(t_max):
        for n in range(dims):
            projection_u = [w for i, w in enumerate(u_list) if i != n]
            projection_modes = [i for i in range(dims) if i != n]
            y = list(map(lambda x: contractor(x, projection_u, projection_modes, n), X_train))
            if mode == "TLPP":
                left, right = tlpp(y, w)
            elif mode == "TLDA":
                Sb, Sw = tlda(y, train_label)
                left = Sw
                right = Sb
            elif mode == "MPCA":
                Sm, E = tpca(y)
                left = E
                right = Sm
            elif mode == "BTDLPP":
                Sb, Sw = tlda(y, train_label)
                G, E = tlpp(y, w)
                left = Sw + lambda40 * G
                right = Sb+lambda42 * multiband_pho + lambda41 * np.eye(oldshape[n])

            u0 = getvalvec(left, right, newshape[n])
            u_list[n] = u0/np.linalg.norm(u0,'fro')

    return u_list


def dimension_reduction(X_train, X_test, u_list):
    """
    功能：得到投影矩阵后，逐个降维
    """
    x_train = []
    dim = len(u_list)
    for i in range(len(X_train)):
        x = X_train[i]
        for n in range(dim):
            x = tg.mode_dot(x, u_list[n], mode=n)
        x_train.append(np.reshape(x, -1))
    x_test = []
    for i in range(len(X_test)):
        x = X_test[i]
        for n in range(dim):
            x = tg.mode_dot(x, u_list[n], mode=n)
        x_test.append(np.reshape(x, -1))
    x_train = np.asarray(x_train)
    x_test = np.asarray(x_test)
    return x_train, x_test
