import cv2
import face_recognition
import os
import numpy as np
import csv
import time
from datetime import datetime

# Allowed attendance time (8 PM – 9 PM)
start_time = "20:00"
end_time = "21:00"

# Function to check valid attendance time
def is_valid_time():
    now = datetime.now().strftime("%H:%M")
    return start_time <= now <= end_time


# Dataset path
path = 'dataset'
images = []
classNames = []
myList = os.listdir(path)

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])


# Encode faces
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList


encodeListKnown = findEncodings(images)
print("Encoding Complete")


# To prevent duplicate entries
markedNames = set()

# Mark attendance
def markAttendance(name):

    if name in markedNames:
        return

    now = datetime.now()
    timeString = now.strftime('%H:%M:%S')

    with open('attendance.csv', 'a', newline='') as f:
        writer = csv.writer(f)

        if is_valid_time():
            writer.writerow([name, timeString, "Present"])
        else:
            writer.writerow([name, timeString, "CHEATER"])

    markedNames.add(name)


# Start webcam
cap = cv2.VideoCapture(0)

# Camera runs only 10 seconds
start_time_program = time.time()

while True:
    success, img = cap.read()

    # Close camera after 10 seconds
    if time.time() - start_time_program > 10:
        break

    imgS = cv2.resize(img, (0,0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):

        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:

            name = classNames[matchIndex].upper()

            y1,x2,y2,x1 = faceLoc
            y1,x2,y2,x1 = y1*4,x2*4,y2*4,x1*4

            cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.rectangle(img,(x1,y2-35),(x2,y2),(0,255,0),cv2.FILLED)

            cv2.putText(img,name,(x1+6,y2-6),
                        cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),2)

            if not is_valid_time():
                cv2.putText(img,"CHEATER",(50,50),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

            markAttendance(name)

    cv2.imshow('Webcam', img)

    if cv2.waitKey(1) == 13:
        break

cap.release()
cv2.destroyAllWindows()