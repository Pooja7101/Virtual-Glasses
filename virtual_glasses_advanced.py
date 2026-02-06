import cv2

# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# =========================
# LOAD GLASSES
# =========================
glasses_list = [
    "glasses/g1.png",
    "glasses/g2.png"
]

current_glass = 0

# =========================
# START CAMERA
# =========================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    # load current glasses
    glass = cv2.imread(
        glasses_list[current_glass],
        cv2.IMREAD_UNCHANGED
    )

    if glass is None:
        print("Image not found!")
        break

    # add alpha channel if missing
    if glass.shape[2] == 3:
        glass = cv2.cvtColor(glass, cv2.COLOR_BGR2BGRA)

    for (x, y, w, h) in faces:

        new_width = w
        new_height = int(glass.shape[0] * new_width / glass.shape[1])

        resized = cv2.resize(glass, (new_width, new_height))

        y_offset = y + int(h/4)

        if y_offset + new_height > frame.shape[0]:
            continue
        if x + new_width > frame.shape[1]:
            continue

        roi = frame[y_offset:y_offset+new_height,
                    x:x+new_width]

        overlay = resized[:, :, :3]
        mask = resized[:, :, 3]

        roi[mask != 0] = overlay[mask != 0]

    cv2.imshow("Virtual Glasses", frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

    if key == ord('1'):
        current_glass = 0

    if key == ord('2'):
        current_glass = 1

cap.release()
cv2.destroyAllWindows()
