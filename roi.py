import cv2

image = cv2.imread("dataset/tuck/chn_3m_full_list_0001393.jpg")

x, y, w, h = cv2.selectROI(
    "select diving region",
    image,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

roi = (x, y, x + w, y + h)

print(roi)