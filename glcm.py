import cv2
import matplotlib.pyplot as plt
import numpy as np
# from Gabor import gabor_kernel,gabor_filter_bank
from matplotlib import rcParams
plt.rcParams['font.family']="Times New Roman"


def gabor_filter(image, theta, sigma, frequency):
    """
    Apply Gabor filter to image.

    Args:
        image: Input image.
        theta: Orientation of Gabor filter.
        sigma: Standard deviation of Gabor filter.
        frequency: Frequency of Gabor filter.

    Returns:
        Filtered image.
    """
    height, width = image.shape
    x = np.arange(-width / 2, width / 2)
    y = np.arange(-height / 2, height / 2)
    xx, yy = np.meshgrid(x, y)
    x_theta = xx * np.cos(theta) + yy * np.sin(theta)
    y_theta = -xx * np.sin(theta) + yy * np.cos(theta)
    g = np.exp(-(x_theta ** 2 + y_theta ** 2) / (2 * sigma ** 2)) * np.cos(2 * np.pi * frequency * x_theta)
    filtered_image = np.fft.ifftshift(
        np.fft.ifft2(np.fft.fftshift(np.fft.fft2(image)) * np.fft.fftshift(np.fft.fft2(g))))
    return np.abs(filtered_image)


def normalized(pairwise):
    min_vals = pairwise.min()
    max_vals = pairwise.max()
    normalized_pairwise = (pairwise - min_vals) / (max_vals - min_vals)
    return normalized_pairwise


def extract_gabor_features(image, orientations, frequencies, sigma):
    """
    Extract Gabor texture features from image.

    Args:
        image: Input image.
        orientations: List of orientations for Gabor filters.
        frequencies: List of frequencies for Gabor filters.
        sigma: Standard deviation of Gabor filters.

    Returns:
        Feature vector.
    """
    feature = []
    k=0
    for i,theta in enumerate(orientations):
        for j,frequency in enumerate(frequencies):
            filtered_image = gabor_filter(image, theta, sigma, frequency)
            k+=1
            feature.append(filtered_image)
    #         plt.subplot(4,4,k)
    #         plt.imshow(normalized(filtered_image),"gray")
    # plt.show()

    return feature
def normalized(pairwise):
    min_vals = pairwise.min()
    max_vals = pairwise.max()
    normalized_pairwise = (pairwise - min_vals) / (max_vals - min_vals)
    return normalized_pairwise


def fast_glcm(img, vmin, vmax, levels, kernel_size, distance, angle):
    mi, ma = vmin, vmax
    ks = kernel_size
    h, w = img.shape
    # digitize
    bins = np.linspace(mi, ma + 1, levels + 1)
    gl1 = np.digitize(img, bins) - 1
    # make shifted image
    dx = distance * np.cos(np.deg2rad(angle))
    dy = distance * np.sin(np.deg2rad(-angle))
    mat = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    gl2 = cv2.warpAffine(gl1, mat, (w, h), flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_REPLICATE)
    # make glcm
    glcm = np.zeros((levels, levels, h, w), dtype=np.uint8)
    for i in range(levels):
        for j in range(levels):
            mask = ((gl1 == i) & (gl2 == j))
            glcm[i, j, mask] = 1

    kernel = np.ones((ks, ks), dtype=np.uint8)
    for i in range(levels):
        for j in range(levels):
            glcm[i, j] = cv2.filter2D(glcm[i, j], -1, kernel)

    glcm = glcm.astype(np.float32)
    return glcm



def get_feature(glcm, levels=16, ks=7):
    _, _, h, w = glcm.shape
    # 计算最大值
    max_ = np.max(glcm, axis=(0, 1))
    # 计算熵
    pnorm = glcm / np.sum(glcm, axis=(0, 1)) + 1. / ks ** 2
    ent = np.sum(-pnorm * np.log(pnorm), axis=(0, 1))
    # 均值/标准差/对比度/相异性/同质性/角二阶距
    mean, std2, cont, diss, homo, asm, corr = [np.zeros((h, w), dtype=np.float32) for x in range(7)]
    for i in range(levels):
        for j in range(levels):
            mean += glcm[i, j] * i / (levels) ** 2  # 计算均值
            cont += glcm[i, j] * (i - j) ** 2  # 计算对比度
            diss += glcm[i, j] * np.abs(i - j)  # 计算相异性
            homo += glcm[i, j] / (1. + (i - j) ** 2)  # 计算同质性
            asm += glcm[i, j] ** 2  # 计算角二阶距
            corr += glcm[i, j] * i * j

    # 计算能量
    ene = np.sqrt(asm)
    # 计算标准差
    for i in range(levels):
        for j in range(levels):
            std2 += (glcm[i, j] * i - mean) ** 2

    std = np.sqrt(std2)
    name = ["(a)Mean","(b)Variance","(c)Contrast","(d)Dissimilarity ","(e)Homogeneity","(f)Second Moment","(g)Correlation","(h)Entropy"]
    feature = [mean, std, cont, diss, homo, asm, corr,ent]
    fig, axes = plt.subplots(2, 4, figsize=(8, 4))
    for i,ax in enumerate(axes.flatten()):
        feature[i] =normalized(feature[i])
    #     v = 1
    #     if i==1:v=0.8
    #     if i ==2 :v = 0.5
    #     if i ==5: v=0.1
    #     ax.imshow(feature[i],"gray",vmax=v)
    #     ax.set_title(name[i],fontsize=12,y=-0.15)
    #     plt.xticks([])
    #     plt.yticks([])
    #     ax.axis('off')
    # fig.subplots_adjust(wspace=0.1, hspace=0.1)
    # plt.show()

    return feature

def calu_glcm(img, vmin=0, vmax=255, levels=16, ks=7, distance=1.0, angle=0.0):
    glcm = fast_glcm(img, vmin, vmax, levels, ks, distance, angle)
    feature1 = get_feature(glcm)
    feature1.append(img)
    # feature2 = gabor_filter_bank(img, thetas, lambd, sigmas, gammas, ksize)
    return np.asarray(feature1)

'''
I= cv2.imread("D:\Desktop\SAR-project\sml\code\data\sar\sheyang_3_C_009_002_.tif")
I_gray = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
feature1 = calu_glcm(I_gray)
# 显示图像
cv2.imshow('feature', feature1)

# 等待按键事件，按任何键退出
cv2.waitKey(0)

# 关闭所有OpenCV窗口
cv2.destroyAllWindows()
'''