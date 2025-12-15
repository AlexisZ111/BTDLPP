import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mutual_info_score
from skimage.util import img_as_ubyte

# 计算皮尔逊相关系数
def pearson_correlation(X1, X2):
    mean_X1 = np.mean(X1)
    mean_X2 = np.mean(X2)
    cov_X1_X2 = np.sum((X1 - mean_X1) * (X2 - mean_X2))
    std_X1 = np.sqrt(np.sum((X1 - mean_X1)**2))
    std_X2 = np.sqrt(np.sum((X2 - mean_X2)**2))
    return cov_X1_X2 / (std_X1 * std_X2)

# 计算斯皮尔曼等级相关系数
def spearman_correlation(X1, X2):
    return spearmanr(X1.flatten(), X2.flatten()).correlation

# 计算互相关系数
def cross_correlation(X1, X2):
    mean_X1 = np.mean(X1)
    mean_X2 = np.mean(X2)
    cov_X1_X2 = np.sum((X1 - mean_X1) * (X2 - mean_X2))
    std_X1 = np.sqrt(np.sum((X1 - mean_X1)**2))
    std_X2 = np.sqrt(np.sum((X2 - mean_X2)**2))
    return cov_X1_X2 / (std_X1 * std_X2)

# 计算欧几里得距离
def euclidean_distance(X1, X2):
    return np.sqrt(np.sum((X1 - X2)**2))

# 计算曼哈顿距离
def manhattan_distance(X1, X2):
    return np.sum(np.abs(X1 - X2))

# 计算互信息量（Mutual Information）
def mutual_information(X1, X2):
    # 将图像数据展平成一维向量
    X1_flat = X1.flatten()
    X2_flat = X2.flatten()
    return mutual_info_score(X1_flat, X2_flat)

def preprocess(img, n_bins=64):
    if img.min() < 0 or img.max() > 1:
        img = (img - img.min()) / (img.max() - img.min())  # 归一化到 [0, 1]
    img = img_as_ubyte(img)  # 先归一化为 uint8（0~255）
    bins = np.linspace(0, 256, n_bins+1)
    digitized = np.digitize(img.ravel(), bins) - 1
    return digitized
# 根据模式计算相似性矩阵
def compute_similarity_matrix(A, mode):
    """
    计算NB个波段 X1, X2, ... 之间的相似性矩阵
    根据输入的 mode 选择不同的相似性度量
    """
    NB = A.shape[2]
    X_Nb = np.zeros((A.shape[0]*A.shape[1], NB))
    for i in range(NB):
        X_Nb[:,i] = preprocess(A[:, :, i])

    similarity_matrix = np.zeros((NB, NB))

    # 根据模式选择相似度计算方法
    if mode == 'pearson':
        for i in range(NB):
            for j in range(NB):
                similarity_matrix[i][j] = pearson_correlation(X_Nb[:,i], X_Nb[:,j])

    if mode == 'spearman':
        for i in range(NB):
            for j in range(NB):
                similarity_matrix[i][j] = spearman_correlation(X_Nb[:,i], X_Nb[:,j])

    if mode == 'MI':
        for i in range(NB):
            for j in range(NB):
                similarity_matrix[i][j] = mutual_information(X_Nb[:,i], X_Nb[:,j])

    if mode == 'euclidean':
        for i in range(NB):
            for j in range(NB):
                similarity_matrix[i][j] = euclidean_distance(X_Nb[:,i], X_Nb[:,j])

    if mode == 'manhattan':
        for i in range(NB):
            for j in range(NB):
                similarity_matrix[i][j] = manhattan_distance(X_Nb[:,i], X_Nb[:,j])

    row_sum = similarity_matrix.sum(axis=1)
    similarity_matrix /= row_sum[:, np.newaxis]

    return similarity_matrix


