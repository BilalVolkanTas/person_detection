import cv2
from ultralytics import YOLO

model=YOLO('yolov8n.pt')
class_names=model.names

#ID number for 'person'
person_id=None
for idx, name in class_names.items():
    if name=='person':
        person_id=idx
        break

camera=cv2.VideoCapture(0)  #To activate the camera

while True:
    control,frame=camera.read()
    if not control:
        break
#Prediction process using the model
    results=model(frame,verbose=False)[0]

    for box in results.boxes:
        cls_id=int(box.cls[0])

        if cls_id==person_id:
            x1,y1,x2,y2=map(int,box.xyxy[0])
            conf=float(box.conf[0])
            label=class_names[cls_id]

            #Box and labels
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
            cv2.putText(frame,f'{label} {conf:.2f}',(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

  
    cv2.imshow("Camera",frame)  #Opens the camera on the screen

    if cv2.waitKey(1) & 0xFF ==ord("q"):   #Pressing the 'q' key will stop the camera and the code from working.
        break 

camera.release()
cv2.destroyAllWindows()