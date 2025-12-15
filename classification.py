import numpy as np
from sklearn import svm
from sklearn.metrics import accuracy_score, adjusted_rand_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC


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
    # for key, value in class_accuracy.items():
    #     print(f'{key} Accuracy: {value:.2f}')
    print(round(oa, 4), round(aa, 4), round(kappa, 4), class_accuracy)
    return round(oa, 4)






def initialize_parameters(n_x, n_h, n_y):
    np.random.seed(2)

    # 权重和偏置矩阵
    w1 = np.random.randn(n_h, n_x) * 0.01
    b1 = np.zeros(shape=(n_h, 1))
    w2 = np.random.randn(n_y, n_h) * 0.01
    b2 = np.zeros(shape=(n_y, 1))

    # 通过字典存储参数
    parameters = {'w1': w1, 'b1': b1, 'w2': w2, 'b2': b2}

    return parameters


# 2.前向传播
def forward_propagation(X, parameters):
    w1 = parameters['w1']
    b1 = parameters['b1']
    w2 = parameters['w2']
    b2 = parameters['b2']

    # 通过前向传播来计算a2
    z1 = np.dot(w1, X) + b1     # 这个地方需注意矩阵加法：虽然(w1*X)和b1的维度不同，但可以相加
    a1 = np.tanh(z1)            # 使用tanh作为第一层的激活函数
    z2 = np.dot(w2, a1) + b2
    a2 = 1 / (1 + np.exp(-z2))  # 使用sigmoid作为第二层的激活函数

    # 通过字典存储参数
    cache = {'z1': z1, 'a1': a1, 'z2': z2, 'a2': a2}

    return a2, cache


# 3.计算代价函数
def compute_cost(a2, Y):
    m = Y.shape[1]      # Y的列数即为总的样本数

    # 采用交叉熵（cross-entropy）作为代价函数
    logprobs = np.multiply(np.log(a2), Y) + np.multiply((1 - Y), np.log(1 - a2))
    cost = - np.sum(logprobs) / m

    return cost


# 4.反向传播（计算代价函数的导数）
def backward_propagation(parameters, cache, X, Y):
    m = Y.shape[1]

    w2 = parameters['w2']

    a1 = cache['a1']
    a2 = cache['a2']

    # 反向传播，计算dw1、db1、dw2、db2
    dz2 = a2 - Y
    dw2 = (1 / m) * np.dot(dz2, a1.T)
    db2 = (1 / m) * np.sum(dz2, axis=1, keepdims=True)
    dz1 = np.multiply(np.dot(w2.T, dz2), 1 - np.power(a1, 2))
    dw1 = (1 / m) * np.dot(dz1, X.T)
    db1 = (1 / m) * np.sum(dz1, axis=1, keepdims=True)

    grads = {'dw1': dw1, 'db1': db1, 'dw2': dw2, 'db2': db2}

    return grads


# 5.更新参数
def update_parameters(parameters, grads, learning_rate=0.4):
    w1 = parameters['w1']
    b1 = parameters['b1']
    w2 = parameters['w2']
    b2 = parameters['b2']

    dw1 = grads['dw1']
    db1 = grads['db1']
    dw2 = grads['dw2']
    db2 = grads['db2']

    # 更新参数
    w1 = w1 - dw1 * learning_rate
    b1 = b1 - db1 * learning_rate
    w2 = w2 - dw2 * learning_rate
    b2 = b2 - db2 * learning_rate

    parameters = {'w1': w1, 'b1': b1, 'w2': w2, 'b2': b2}

    return parameters


# 建立神经网络
def nn_model(X, Y, n_h, n_input, n_output, num_iterations=10000, print_cost=False):
    np.random.seed(3)

    n_x = n_input           # 输入层节点数
    n_y = n_output          # 输出层节点数

    # 1.初始化参数
    parameters = initialize_parameters(n_x, n_h, n_y)

    # 梯度下降循环
    for i in range(0, num_iterations):
        # 2.前向传播
        a2, cache = forward_propagation(X, parameters)
        # 3.计算代价函数
        cost = compute_cost(a2, Y)
        # 4.反向传播
        grads = backward_propagation(parameters, cache, X, Y)
        # 5.更新参数
        parameters = update_parameters(parameters, grads)

        # 每1000次迭代，输出一次代价函数
        if print_cost and i % 1000 == 0:
            print('迭代第%i次，代价函数为：%f' % (i, cost))

    return parameters


# 6.模型评估
def predict(parameters, x_test, y_test):
    w1 = parameters['w1']
    b1 = parameters['b1']
    w2 = parameters['w2']
    b2 = parameters['b2']

    z1 = np.dot(w1, x_test) + b1
    a1 = np.tanh(z1)
    z2 = np.dot(w2, a1) + b2
    a2 = 1 / (1 + np.exp(-z2))

    # 结果的维度
    n_rows = a2.shape[0]
    n_cols = a2.shape[1]

    # 预测值结果存储
    output = np.empty(shape=(n_rows, n_cols), dtype=int)

    for i in range(n_rows):
        for j in range(n_cols):
            if a2[i][j] > 0.5:
                output[i][j] = 1
            else:
                output[i][j] = 0

    # 将独热编码反转为标签
    output = encoder.inverse_transform(output.T)
    output = output.reshape(1, output.shape[0])
    output = output.flatten()


    count = 0
    for k in range(0, n_cols):
        if output[k] == y_test[k]:
            count = count + 1
    acc = count / int(a2.shape[1]) * 100
    print('准确率：%.2f%%' % acc)

    return output


def classifier(x_train, train_label, x_test, test_label, k=5,area=None,save=False):
    # list_k = [3, 4, 5, 6, 7, 8, 9]
    # best_score = 0
    # for k in list_k:  # 外层循环搜索k
    #     knn = KNeighborsClassifier(n_neighbors=k)
    #     scores = cross_val_score(knn, x_train, train_label, cv=3)  # 3折交叉验证
    #     score = np.mean(scores)  # 当前这一组超参数在验证集上的平均分
    #     if score > best_score:
    #         best_k, best_score = k, score
    # print("best_k=", best_k)
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(x_train, train_label)
    y_pred = knn.predict(x_test)
    oa = evaluation(test_label, y_pred)

    if save:
        name = area + str(oa)
        np.save(name, y_pred)

    return oa


def plurality_voting_fusion(R1, R2, R3, K):
    """
    Perform plurality voting fusion on three classification result sequences.

    Parameters:
    - R1, R2, R3: classification result sequences (arrays of length N)
    - K: number of classes

    Returns:
    - R_fusion: fused classification result sequence
    """
    # Stack the three classification results vertically (shape: N x 3)
    results = np.vstack([R1, R2, R3]).T  # Transpose to align each pixel with its votes

    # Initialize the output array for fused result
    R_fusion = np.zeros(len(R1), dtype=int)

    # Perform plurality voting for each pixel
    for i in range(len(R1)):
        # Count the occurrences of each class for the current pixel
        class_counts = np.bincount(results[i].astype(int), minlength=K)

        # Assign the class with the highest vote to the fused result
        R_fusion[i] = np.argmax(class_counts)

    return R_fusion

def classifier_decision_fusion(x_train0, x_train1, x_train2, train_label, x_test0, x_test1, x_test2, test_label, k=5,area=None,save=False):
    # list_k = [3, 4, 5, 6, 7, 8, 9]
    # best_score = 0
    # for k in list_k:  # 外层循环搜索k
    #     knn = KNeighborsClassifier(n_neighbors=k)
    #     scores = cross_val_score(knn, x_train, train_label, cv=3)  # 3折交叉验证
    #     score = np.mean(scores)  # 当前这一组超参数在验证集上的平均分
    #     if score > best_score:
    #         best_k, best_score = k, score
    # print("best_k=", best_k)

    #-0
    knn0 = KNeighborsClassifier(n_neighbors=k)
    knn0.fit(x_train0, train_label)
    y_pred0 = knn0.predict(x_test0)

    #-1
    knn1 = KNeighborsClassifier(n_neighbors=k)
    knn1.fit(x_train1, train_label)
    y_pred1 = knn1.predict(x_test1)

    #-2
    knn2 = KNeighborsClassifier(n_neighbors=k)
    knn2.fit(x_train2, train_label)
    y_pred2 = knn2.predict(x_test2)

    class_name = np.unique(test_label)
    class_num = len(class_name)
    y_fusion = plurality_voting_fusion(y_pred0, y_pred1, y_pred2, class_num)

    oa = evaluation(test_label, y_fusion)

    if save:
        name = area + str(oa)
        np.save(name, y_fusion)


