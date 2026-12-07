import cv2

image = cv2.imread("dataset/pike/practice3_0065555.jpg")

x, y, w, h = cv2.selectROI(
    "select diving region",
    image,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

roi = (x, y, x + w, y + h)

print(roi)