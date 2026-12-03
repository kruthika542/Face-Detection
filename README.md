# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Name:Kruthika R
## Reg no: 212225240075

## Aim

To write a Python program using OpenCV to perform the following image manipulations:\
i) Extract ROI from an image.\
ii) Perform face detection using Haar Cascades in static images.\
iii) Perform eye detection in images.\
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above
- OpenCV library (`opencv-python`)
- Matplotlib library (`matplotlib`)
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm
1. Import the required libraries such as OpenCV, NumPy, Matplotlib and OS.

2. Read the input image using cv2.imread().

3. Convert the original image from BGR to RGB and display it.

4. Extract the Region of Interest (ROI) using array slicing.

5. Create a mask and perform image segmentation using cv2.bitwise_and().

6. Convert the image into grayscale using cv2.cvtColor().

7. Apply Gaussian Blur to reduce noise in the image.

8. Perform Canny Edge Detection and find contours using OpenCV functions.

9. Load the MobileNet-SSD model and detect objects with confidence greater than 0.5.

10. Draw bounding boxes with object labels and display the final output images using Matplotlib.

## PROGRAM
## Import libraries
```
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

## Load the input image
```
img = cv2.imread("face.jpg")

if img is None:
    print("Image not found! Check the file name.")
else:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(6, 6))
    plt.imshow(img_rgb)
    plt.title("Original Image")
    plt.axis("off")
    plt.show()
```

## Load Haar Cascade Classifiers
```
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

print("Face Cascade Loaded:", not face_cascade.empty())
print("Eye Cascade Loaded:", not eye_cascade.empty())
```

## Convert image into grayscale
```
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

plt.figure(figsize=(6, 6))
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")
plt.show()
```

## Extract Region of Interest (ROI)
```
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

if len(faces) > 0:
    x, y, w, h = faces[0]

    roi = img_rgb[y:y+h, x:x+w]

    plt.figure(figsize=(5, 5))
    plt.imshow(roi)
    plt.title("Extracted ROI")
    plt.axis("off")
    plt.show()
else:
    print("No face detected!")
```

## Face detection in static image
```
face_img = img.copy()

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

for (x, y, w, h) in faces:
    cv2.rectangle(
        face_img,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

face_img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(7, 7))
plt.imshow(face_img_rgb)
plt.title("Face Detection")
plt.axis("off")
plt.show()
```

## Eye detection in images
```
eye_img = img.copy()

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

for (x, y, w, h) in faces:

    roi_gray = gray[y:y+h, x:x+w]
    roi_color = eye_img[y:y+h, x:x+w]

    eyes = eye_cascade.detectMultiScale(
        roi_gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            roi_color,
            (ex, ey),
            (ex+ew, ey+eh),
            (255, 0, 0),
            2
        )

eye_img_rgb = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(7, 7))
plt.imshow(eye_img_rgb)
plt.title("Eye Detection")
plt.axis("off")
plt.show()
```
## Face Detection with Label
```
face_label_img = img.copy()

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

for (x, y, w, h) in faces:

    # Draw rectangle around the face
    cv2.rectangle(
        face_label_img,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    # Add label
    cv2.putText(
        face_label_img,
        "Face Detected",
        (x, y-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

# Convert BGR to RGB
face_label_img = cv2.cvtColor(
    face_label_img, cv2.COLOR_BGR2RGB
)

# Display result
plt.figure(figsize=(8, 8))
plt.imshow(face_label_img)
plt.title("Face Detection with Label")
plt.axis("off")
plt.show()
```
## OUTPUT
## ORIGINAL IMAGE
<img width="510" height="692" alt="image" src="https://github.com/user-attachments/assets/ba8af02b-7084-4abb-8ac3-71e76b62c111" />

## GRAYSCALE IMAGE
<img width="526" height="703" alt="image" src="https://github.com/user-attachments/assets/6d6d203b-637e-4bc0-8e94-a142f5f5b7c6" />

## EXTRACTED ROI
<img width="547" height="571" alt="image" src="https://github.com/user-attachments/assets/3fb0fd52-e5dd-4a64-a65e-926e47cd3395" />

## FACE DECTECTION
<img width="562" height="790" alt="image" src="https://github.com/user-attachments/assets/b39742ad-8725-4337-9dec-29276f9f168d" />

## EYE DECTECTION 
 <img width="580" height="782" alt="image" src="https://github.com/user-attachments/assets/0d343e77-a99f-4988-b704-1d0792651376" />

## FACE DETECTION WITH LABEL
<img width="467" height="647" alt="image" src="https://github.com/user-attachments/assets/35521e03-b89f-4bb3-b826-68b8c3685245" />

## Result :
Thus, to write a Python program using OpenCV to perform image manipulations for the given objectives is executed sucessfully.

