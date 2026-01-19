"""for video"""

import numpy as np
import matplotlib.pyplot as plt
import cv2



cap = cv2.VideoCapture(0)
w = int(cap.get(3))
h = int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)

driver = cv2.VideoWriter_fourcc(*'Mp4v')
out = cv2.VideoWriter('output.mp4',driver,fps,(w,h))

viola_jonas_maths = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

while True:
    res , frames = cap.read()
    if res == True:
        coordinates,num_of_faces = viola_jonas_maths.detectMultiScale2(frames)
        print(f"coordinates:{coordinates}")
        print(f"Num of faces recognized:{len(num_of_faces)}")

        for i in range(len(num_of_faces)):
            values = coordinates[i]
            x1 = values[0]
            y1 = values[1]
            w = values[2]
            h = values[3]
            cv2.rectangle(frames,(x1,y1),(w+x1,h+y1),(0,0,255), 2)
            cv2.putText(frames,'Recognized faces',(x1,y1),cv2.FONT_HERSHEY_COMPLEX_SMALL,1,(0,255,0),1)
        cv2.imshow('frames:',frames)
        out.write(frames)
        if cv2.waitKey(27)==ord('q'):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()

"""I read video frames using VideoCapture, applied face detection on each frame, drew bounding boxes around
 detected faces, displayed the frames in real time, and saved the processed video using VideoWriter."""