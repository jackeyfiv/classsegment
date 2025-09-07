import numpy as np
import cv2
from matplotlib import pyplot as plt
from matplotlib.pyplot import title

if __name__ == '__main__':
    img = cv2.imread(r'D:\data\test\date\train\img/211008-24+4w_2-1.png')
    mask = cv2.imread(r'D:\data\test\date\train\masks/211008-24+4w_2-1.png')
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img_gray,(256,256))
    def td(img):
      laplacian = cv2.Laplacian(img_gray, cv2.CV_64F, ksize=3)
      sobelx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=5)
      sobely = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=5)
      plt.subplot(2,2,1),plt.imshow(img,cmap='gray')
      plt.title('Original'), plt.xticks([]), plt.yticks([])
      plt.subplot(2,2,2),plt.imshow(laplacian,cmap='gray')
      plt.title('Laplacian'), plt.xticks([]), plt.yticks([])
      plt.subplot(2,2,3),plt.imshow(sobelx,cmap='gray')
      plt.title('Sobelx'), plt.xticks([]), plt.yticks([])
      plt.subplot(2,2,4),plt.imshow(sobely,cmap='gray')
      plt.title('Sobely'), plt.xticks([]), plt.yticks([])
      plt.show()


    def equ(img):
        equ= cv2.equalizeHist(img)
        res = np.hstack((img, equ))
        plt.imshow(res,cmap='gray')
        plt.show()

    def erodil(img):
        kernel = np.ones((3,3),np.uint8)
        erosion = cv2.erode(img, kernel, iterations = 1)
        dilation = cv2.dilate(img, kernel, iterations = 1)
        opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        closing = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        gradient = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)
        tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)
        plt.figure(figsize=(10,10))
        plt.subplot(2,4,1),plt.imshow(img,cmap='gray'),plt.title('Original'), plt.xticks([]), plt.yticks([])
        plt.subplot(2,4,2),plt.imshow(erosion),plt.title('Erosion'), plt.xticks([]), plt.yticks([])
        plt.subplot(2,4,3),plt.imshow(dilation),plt.title('Dilation'), plt.xticks([]), plt.yticks([])
        plt.subplot(2,4,4),plt.imshow(opening),plt.title('opening'), plt.xticks([]), plt.yticks([])
        plt.subplot(2,4,5),plt.imshow(closing),plt.title('closing'), plt.xticks([]), plt.yticks([])
        plt.subplot(2,4,6),plt.imshow(gradient),plt.title('gradient'), plt.xticks([]), plt.yticks([])
        plt.subplot(2,4,7),plt.imshow(tophat),plt.title('tophat'), plt.xticks([]), plt.yticks([])
        plt.subplot(2,4,8),plt.imshow(blackhat),plt.title('blackhat'), plt.xticks([]), plt.yticks([])
        plt.show()

    def thresh(img):
        ret,thresh1=cv2.threshold(img,127,255,cv2.THRESH_BINARY)
        ret,thresh2=cv2.threshold(img,127,255,cv2.THRESH_BINARY_INV)
        ret,thresh3=cv2.threshold(img,127,255,cv2.THRESH_TRUNC)
        ret,thresh4=cv2.threshold(img,127,255,cv2.THRESH_TOZERO)
        ret,thresh5=cv2.threshold(img,127,255,cv2.THRESH_TOZERO_INV)
        titles=['original','binary','binaryinv','trunc','tozero','tozeroinv']
        imgages=[img,thresh1,thresh2,thresh3,thresh4,thresh5]
        for i in range(6):
            plt.subplot(2,6,i+1),plt.imshow(imgages[i],cmap='gray')
            plt.title(titles[i]), plt.xticks([]), plt.yticks([])
        plt.show()


    def featurecap(img):
        # 确保是彩色图像
        if len(img.shape) == 2:  # 如果是灰度图
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # 转换为灰度图进行角点检测
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = np.float32(gray)

        # Harris角点检测
        dst = cv2.cornerHarris(gray, 3, 3, 0.04)
        dst = cv2.dilate(dst, None)

        # 在原图上标记角点
        img[dst > 0.01 * dst.max()] = [0, 0, 255]  # 红色标记

        # 显示结果
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.show()


    def shi_tomasi_featurecap(img):
        if len(img.shape) == 2:  # 如果是灰度图
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
        corners = np.int0(corners)

        result = img.copy()
        for corner in corners:
            x, y = corner.ravel()
            cv2.circle(result, (x, y), 4, (0, 255, 0), -1)  # 绿色圆点标记

        cv2.imshow('Shi-Tomasi Corners', result)
        cv2.waitKey(0)


    def edges(img):
        edges = cv2.Canny(img, 100, 200)
        plt.imshow(edges,cmap='gray')
        plt.show()
    edges(img)














