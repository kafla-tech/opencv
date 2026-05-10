import cv2
import numpy as np
from mss import mss

faces = cv2.CascadeClassifier('facec.xml')

if faces.empty():
    print("Ошибка загрузки каскада")

with mss() as sct:
    monitor = sct.monitors[1]

    while True:
        screenshot = sct.grab(monitor)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        result = faces.detectMultiScale(gray, 1.2, 6)

        for (x, y, w, h) in result:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 100), 3)

        cv2.imshow("Screen_Face", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()