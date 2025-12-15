import random
from sklearn.neighbors import NearestNeighbors
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import cupy as cp
import os
from sklearn.feature_selection import mutual_info_classif
os.environ['OMP_NUM_THREADS'] = '8'
from scipy.stats import pearsonr
import xgboost as xgb
import shap
from scipy.stats import spearmanr

def compute_class_distances(A, labels):
    '''
    计算平均类内距离和平均类间距离
    input:
    A: 数据样本
    labels: 数据标签
    output:
    dis_within:类内距离
    dis_between:类间距离
    '''
    N = A.shape[0]
    A_flat = A.reshape(N, -1)
    unique_labels = np.unique(labels)

    dis_within = []
    dis_between = []
    weight_dis_within = []
    weight_dis_between = []

    #每个类别的均值
    class_centers = {}
    for label in unique_labels:
        class_samples = A_flat[labels == label]
        class_center = np.mean(class_samples, axis=0)
        class_centers[label] = class_center

    #类内距离
    num_class_samples = []
    for label in unique_labels:
        class_samples = A_flat[labels == label]
        class_center = class_centers[label]
        distance = np.linalg.norm(class_samples - class_center,axis=1)
        dis_within.append(np.mean(distance))
        weight = class_samples.shape[0]/N
        weight_dis_within.append(weight*np.mean(distance))
        num_class_samples.append(class_samples.shape[0])

    # 平均类内距离
    avg_dis_within = np.mean(dis_within)
    # 加权类内距离
    wei_dis_within = np.mean(weight_dis_within)

    #类间距离
    for i, label1 in enumerate(unique_labels):
        for j, label2 in enumerate(unique_labels[i+1:]):
            center1 = class_centers[label1]
            center2 = class_centers[label2]
            weight = (num_class_samples[i]*num_class_samples[j])/(N*N)
            distence = np.linalg.norm(center1 - center2)
            dis_between.append(distence)
            weight_dis_between.append(weight*distence)

    #平均类间距离
    avg_dis_between = np.mean(dis_between)
    #加权类间距离
    wei_dis_between = np.mean(weight_dis_between)

    return avg_dis_within,  avg_dis_between,wei_dis_within, wei_dis_between

def compute_cluster_distances(A, labels, alpha=0.9,n_clusters=1):
    """
    用聚类的方式寻找样本中心,舍弃孤立点
    """
    N = A.shape[0]
    A_flat = A.reshape(N, -1)
    unique_labels = np.unique(labels)
    centers = []
    within_class_distances = []

    for class_label in unique_labels:
        class_samples = A_flat[labels == class_label]
        # 聚类并找到离群点,聚类数量取1
        kmeans = KMeans(n_clusters=n_clusters,random_state=42).fit(class_samples)
        # 获取聚类中心
        class_center = kmeans.cluster_centers_[0]
        centers.append(class_center)

        # 计算每个点与类中心的距离
        dis_to_center = np.linalg.norm(class_samples - class_center,axis=1)
        # 升序排列,选择前alpha%的点
        sorted_dis_to_center = np.sort(dis_to_center)
        threshold = np.percentile(sorted_dis_to_center, alpha)
        selected_samples = class_samples[dis_to_center > threshold]

        if selected_samples.shape[0] > 1:
            # within_class_dist = np.mean(euclidean_distances(selected_samples,selected_samples))
            within_class_dist = np.mean(np.linalg.norm(selected_samples - class_center,axis=1))
        else:
            within_class_dist = 0

        within_class_distances.append(within_class_dist)

    # 类间距离:计算每个类别中心的距离
    centers = np.array(centers)
    between_class_distances = euclidean_distances(centers, centers)
    np.fill_diagonal(between_class_distances, 0)

    # 计算平均类间距离和类内距离
    average_within_class_distance = np.mean(within_class_distances)
    average_between_class_distance = np.mean(between_class_distances[between_class_distances>0])

    print('类内距离',within_class_distances)
    print('类间距离',between_class_distances)


    return average_within_class_distance, average_between_class_distance, between_class_distances/average_within_class_distance

def compute_kmeans_evaluation(A, labels):
    N = A.shape[0]
    A_flat = A.reshape(N, -1)
    unique_labels = np.unique(labels)

    # 数据标准化
    scaler = StandardScaler()
    scaler_A = scaler.fit_transform(A_flat)

    # 聚类
    kmeans = KMeans(n_clusters=len(unique_labels),random_state=42)
    kmeans_labels = kmeans.fit_predict(scaler_A)

    # 计算聚类质量指标
    # 1.轮廓系数
    silhouette_avg = silhouette_score(scaler_A, kmeans_labels)
    print('轮廓系数', silhouette_avg)
    # 2.Davies-Bouldin指数
    db_index = davies_bouldin_score(scaler_A, kmeans_labels)
    print('Davies-Bouldin指数', db_index)
    # 3. Clainski-Harabasz指数
    ch_index = calinski_harabasz_score(scaler_A, kmeans_labels)
    print('calinski-harabasz指数', ch_index)

    # PCA可视化降维
    pca = PCA(n_components=2)
    reduced_A = pca.fit_transform(scaler_A)

    plt.scatter(reduced_A[:, 0], reduced_A[:, 1], c=kmeans_labels, cmap='viridis')
    plt.title('K-means clustering')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.show()


def dis_matrix_one_class(A, labels, k_class_label, M_num=4, seed=42):
    '''
    一类中找几个像素点计算距离矩阵--参考论文中的方法
    '''
    # 找到k类样本的索引
    class_indices = np.where(labels == k_class_label)[0]

    # 从k类中随机选择M个样本
    np.random.seed(seed)
    selected_indices = np.random.choice(class_indices, M_num, replace=False)
    selected_samples = A[selected_indices]

    # 选择的样本展开为二维数据
    reshaped_samples = selected_samples.reshape(M_num, -1)

    # 计算欧氏距离
    distance_matrix = euclidean_distances(reshaped_samples, reshaped_samples)

    dis_mean = np.mean(distance_matrix)

    print('dis_mean', dis_mean)

    return distance_matrix,dis_mean


def neighborhood_consistency(X_original, X_reduced, k=5):
    X_original = X_original.reshape(len(X_original), -1)
    X_reduced = X_reduced.reshape(len(X_reduced), -1)
    knn_original = NearestNeighbors(n_neighbors=k).fit(X_original)
    knn_reduced = NearestNeighbors(n_neighbors=k).fit(X_reduced)

    neighbors_original = knn_original.kneighbors(X_original)[1]
    neighbors_reduced = knn_reduced.kneighbors(X_reduced)[1]

    consistency_scores = []
    for i in range(len(X_original)):
        original_neighbors = set(neighbors_original[i])
        reduced_neighbors = set(neighbors_reduced[i])
        jaccard_similarity = len(original_neighbors.intersection(reduced_neighbors)) / len(original_neighbors.union(reduced_neighbors))
        consistency_scores.append(jaccard_similarity)

    consistency_scores_mean = np.mean(consistency_scores)
    print('consistency_scores', consistency_scores_mean)
    return consistency_scores_mean


def fisher_lpp_score(features, labels, alpha=0.5, k=5, t=1.0):
    """
       计算 Fisher Score + Locality Preserving Index 的联合评估分数

       参数:
           features : ndarray, shape (n_samples, n_features)
               提取后的特征矩阵
           labels : ndarray, shape (n_samples,)
               每个样本的类别标签
           alpha : float
               Fisher Score 和 LPP Index 的权重系数，默认 0.5 表示均衡
           k : int
               构造邻接图时的最近邻数
           t : float
               高斯核的尺度因子（用于构建权重图）

       返回:
           joint_score : float
               联合评估指标（越大代表特征越优）
       """

    n_samples, n_features = features.shape
    classes = np.unique(labels)

    # ----- Fisher Score 部分 -----
    overall_mean = np.mean(features, axis=0)
    Sb = np.zeros((n_features, n_features))  # 类间散度矩阵
    Sw = np.zeros((n_features, n_features))  # 类内散度矩阵

    for c in classes:
        Xc = features[labels == c]
        mean_c = np.mean(Xc, axis=0)
        nc = Xc.shape[0]
        Sb += nc * np.outer(mean_c - overall_mean, mean_c - overall_mean)
        Sw += np.dot((Xc - mean_c).T, Xc - mean_c)

    fisher_score = np.trace(Sb) / (np.trace(Sw) + 1e-6)  # 防止除0

    # ----- LPP Index 部分 -----
    # Step 1: 构建权重图 W
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(features)
    distances, indices = nbrs.kneighbors(features)

    W = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in indices[i][1:]:  # 忽略自身
            diff = features[i] - features[j]
            W[i, j] = np.exp(-np.dot(diff, diff) / (t ** 2))
            W[j, i] = W[i, j]  # 对称

    # Step 2: 计算图嵌入代价 LPP loss
    lpp_loss = 0.0
    for i in range(n_samples):
        for j in range(n_samples):
            if W[i, j] > 0:
                lpp_loss += W[i, j] * np.linalg.norm(features[i] - features[j]) ** 2

    lpp_score = 1.0 / (lpp_loss + 1e-6)  # 距离越小，表示结构保持越好，故取倒数

    # ----- 联合指标 -----
    joint_score = alpha * fisher_score + (1 - alpha) * lpp_score
    print('joint_score:',joint_score)

    return joint_score


def compute_mutual_info(features,labels):
    mi = mutual_info_classif(features, labels)
    MI_sum = np.sum(mi)
    print('mi', MI_sum)
    return MI_sum

def weighted_correlation(features,labels,weights=None):
    if weights is None:
        weights = np.ones(features.shape[0])

    correlation = []
    for i in range(features.shape[1]):
        corr,_ = pearsonr(features[:,i], labels)
        weighted_corr = np.dot(weights,corr)/np.sum(weights)
        correlation.append(corr)

    correlation_sum = np.sum(correlation)
    print('correlation', correlation_sum)
    return correlation_sum


def shap_feature_important(features,labels):
    encoder = LabelEncoder()
    encoder_labels = encoder.fit_transform(labels)
    model = xgb.XGBClassifier()
    model.fit(features, encoder_labels)

    explainer = shap.Explainer(model)
    shap_values = explainer(features)

    # shap.summary_plot(shap_values, features, plot_type="bar")
    n_classes = shap_values.shape[2]
    class_contributions = np.zeros(n_classes)
    for i in range(n_classes):
        class_shap_values = shap_values[:,:,i]
        class_contributions[i] = class_shap_values.values.mean()
    # shap_values_mean = np.abs(class_contributions).mean()
    print('shap_values', class_contributions)
    print('mean', class_contributions.mean())
    print('abs_mean', abs(class_contributions).mean())

    return class_contributions

def pearson_mi(features,labels,weights=None,alpha=0.5,ind_alpha=0.15):
    if weights is None:
        weights = np.ones(features.shape[0])
    ind = int(features.shape[1]*ind_alpha)
    correlation = []
    for i in range(features.shape[1]):
        # if i% 50 == 0:
        #     print('i=', i)
        corr,_ = pearsonr(features[:,i], labels)
        mi = mutual_info_classif(features[:,i].reshape(-1,1), labels,discrete_features=False)
        mi = mi[0]
        weighted_corr = alpha*abs(corr)+(1-alpha)*abs(mi)
        correlation.append(weighted_corr)

    # print('correlation', correlation)
    corr_sort = sorted(correlation,reverse=True)
    mean_corr = np.mean(corr_sort[:ind])
    # print('mean_corr',correlation[0].mean())
    print('mean_corr',5*mean_corr)
    return corr_sort

def pearson_spearmanr(features,labels,alpha=0.5):
    correlation = []
    for i in range(features.shape[1]):
        corr, _ = pearsonr(features[:, i], labels)
        correlation.append(corr)

    correlation_sum = np.sum(correlation)

    corr_spearman = spearmanr(features,labels)
    corr_spearman_sum = np.sum(corr_spearman)

    corr_final = correlation_sum+alpha*corr_spearman_sum
    print('correlation', correlation_sum,'corr_spearman_sum',corr_spearman_sum,'corr_final',corr_final)

    return corr_final

def neighborhood_hit_rate(features,labels,k=30):
    nn = NearestNeighbors(n_neighbors=k+1).fit(features)
    neighbors = nn.kneighbors(features,return_distance=False)[:,1:]
    hit = 0
    for i in range(len(labels)):
        neighbor_labels = labels[neighbors[i]]
        hit += np.sum(neighbor_labels == labels[i])

    hit_rate = hit / (len(labels)*k)
    print('hit rate', hit_rate)