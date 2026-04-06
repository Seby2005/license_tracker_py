import cv2
import numpy as np
from ultralytics import YOLO
from sort.sort import Sort
from util import get_car, read_license_plate, write_csv
import os

coco_model = YOLO('yolov8n.pt')

if os.path.exists('license_plate_detector.pt'):
    license_plate_detector = YOLO('license_plate_detector.pt')
    detecteaza_placute = True
else:
    print("ATENTIE: Nu am gasit 'license_plate_detector.pt'. Se va rula fara detectie numere.")
    license_plate_detector = None
    detecteaza_placute = False

tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

nume_fisier = "sample_license.mp4"
cap = cv2.VideoCapture(nume_fisier)

if not cap.isOpened():
    print(f"Eroare: Nu pot deschide videoclipul '{nume_fisier}'.")
    exit()

vehicles = [2, 3, 5, 7]
results = {}
frame_nmr = -1

cv2.namedWindow('LPR System', cv2.WINDOW_NORMAL)
cv2.resizeWindow('LPR System', 1280, 720)

print("Procesarea a inceput...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_nmr += 1
    results[frame_nmr] = {}

    detections = coco_model(frame, verbose=False)[0]
    detections_ = []

    for detection in detections.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = detection
        if int(class_id) in vehicles:
            detections_.append([x1, y1, x2, y2, score])

    track_ids = tracker.update(np.array(detections_))

    if detecteaza_placute:
        license_plates = license_plate_detector(frame, verbose=False)[0]

        for license_plate in license_plates.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = license_plate

            xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, track_ids)

            if car_id != -1:

                license_plate_crop = frame[int(y1):int(y2), int(x1): int(x2), :]

                license_plate_crop_gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
                _, license_plate_crop_thresh = cv2.threshold(license_plate_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)

                license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)

                if license_plate_text is not None:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                    cv2.putText(frame, license_plate_text, (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                    results[frame_nmr][car_id] = {
                        'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                        'license_plate': {'bbox': [x1, y1, x2, y2],
                                          'text': license_plate_text,
                                          'bbox_score': score,
                                          'text_score': license_plate_text_score}
                    }

    for track in track_ids:
        x1, y1, x2, y2, track_id = track
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {int(track_id)}", (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('LPR System', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('p'):
        cv2.waitKey(0)

if detecteaza_placute:
    print("Scriere rezultate in test.csv...")
    write_csv(results, './test.csv')

cap.release()
cv2.destroyAllWindows()
