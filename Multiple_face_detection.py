"""Multiple faces detection"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


image = cv2.imread('download (1).jpg')
print(f"Image shape is:{image.shape}")

viola_jonas_maths = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

coordinates, num_of_faces = viola_jonas_maths.detectMultiScale2(image)
print(f"coordinates:{coordinates}")
print(f"faces recognized:{len(num_of_faces)}")

"""For multiple face detection, I iterate over all detected bounding boxes returned by the classifier
 and draw a rectangle for each face using OpenCV’s rectangle() function.”"""
for i in range(len(num_of_faces)):
    values = coordinates[i]
    x1 = values[0]
    y1 = values[1]
    w = values[2]
    h = values[3]

    cv2.rectangle(image,(x1,y1),(w+x1,h+y1),(0,0,255),2)

cv2.imshow('people',image)
cv2.waitKey()
cv2.destroyAllWindows()