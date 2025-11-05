import cv2
import numpy as np 
from ultralytics import YOLO
# model = YOLO(r"C:\Users\anjan\Downloads\IIT\yolov8n.pt")
model=YOLO('yolov8n.pt')

cap = cv2.VideoCapture('Videos/vid (4).mp4')

while True:
    success,img= cap.read()
    if success:
        results = model.track(img, persist=True, show=True, tracker="botsort.yaml")

        annotated_frame = results[0].plot()
        scaling_factor = 0.4
        height, width = img.shape[:2]
        new_width = int(width * scaling_factor)
        new_height = int(height * scaling_factor)
        new_frame = cv2.resize(img, (new_width, new_height))

        cv2.imshow("YOLOv8 Tracking", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


cap.release()
cv2.destroyAllWindows()


