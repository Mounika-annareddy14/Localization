#LOCALIZATION
"""Single Face Detection using viola jonas maths """

"""Viola–Jones is a real-time object detection algorithm mainly used for face detection.
 It works by extracting Haar-like features from images, computing them efficiently using integral images, selecting 
 important features using AdaBoost, and organizing classifiers in a cascade to quickly reject non-face regions."""

"""“Haar Cascade is lightweight and fast, suitable for real-time applications with low computational resources. 
CNN-based detectors are more accurate but computationally expensive. Since this task required simple face localization 
and fast execution, Haar Cascade was sufficient.”"""

"""Haar Cascade works on intensity differences, not color information, so grayscale images are sufficient for accurate
 face detection."""

import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('Girl.jpg')
print(image.shape)

#load maths
viola_jonas_maths = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

"""“detectMultiScale2() returns the bounding box coordinates of detected faces and the confidence levels. 
I used the coordinates to draw rectangles around faces.”"""
coordinates , num_of_faces = viola_jonas_maths.detectMultiScale2(image)
print(coordinates)
print(f"Confidence values:{len(num_of_faces)}")

x1 = coordinates[0][0]
y1 = coordinates[0][1]
w = coordinates[0][2]
h = coordinates[0][3]

cv2.rectangle(image,(x1,y1) , (w+x1,h+y1) , (0,0,255),2)


cv2.imshow('Girl' , image)
cv2.waitKey(1)
cv2.destroyAllWindows()