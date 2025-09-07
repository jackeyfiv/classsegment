import cv2 as cv
import numpy as np

# 读取图像
img = cv.imread(r'D:\data\test\date\train\img/211008-24+4w_2-1.png')
assert img is not None, "file could not be read, check with os.path.exists()"
cv.imshow('Original Image', img)
cv.waitKey(0)

# 灰度转换
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
cv.imshow('Gray Image', gray)
cv.waitKey(0)

# 阈值化处理
ret, thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
cv.imshow('Thresholded Image', thresh)
cv.waitKey(0)

# 噪声去除
kernel = np.ones((3, 3), np.uint8)
opening = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel, iterations=2)
cv.imshow('Opening Image', opening)
cv.waitKey(0)

# 确定背景区域
sure_bg = cv.dilate(opening, kernel, iterations=3)
cv.imshow('Sure Background', sure_bg)
cv.waitKey(0)

# 确定前景区域
dist_transform = cv.distanceTransform(opening, cv.DIST_L2, 5)
cv.imshow('Distance Transform', dist_transform)
cv.waitKey(0)

ret, sure_fg = cv.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
cv.imshow('Sure Foreground', sure_fg)
cv.waitKey(0)

# 确定未知区域
sure_fg = np.uint8(sure_fg)
unknown = cv.subtract(sure_bg, sure_fg)
cv.imshow('Unknown Region', unknown)
cv.waitKey(0)

# 标记标签
ret, markers = cv.connectedComponents(sure_fg)
cv.imshow('Markers before adjustment', np.uint8(markers))
cv.waitKey(0)

# Add one to all labels so that sure background is not 0, but 1
markers = markers + 1
cv.imshow('Markers after adding 1', np.uint8(markers))
cv.waitKey(0)

# Now, mark the region of unknown with zero
markers[unknown == 255] = 0
cv.imshow('Markers with unknown marked as 0', np.uint8(markers))
cv.waitKey(0)

markers = cv.watershed(img, markers)
# 由于分水岭结果中 -1 是边界，其他值是不同区域，这里简单处理显示
markers_display = np.uint8(markers)
cv.imshow('Watershed Markers', markers_display)
cv.waitKey(0)

# The boundary region will be marked with -1.
img[markers == -1] = [255, 0, 0]
cv.imshow('Final Image with Boundaries', img)
cv.waitKey(0)

# Convert markers to CV_8U type
markers = np.uint8(markers)
cv.imshow('Final Markers', markers)
cv.waitKey(0)

cv.destroyAllWindows()