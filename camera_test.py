import cv2

camera = cv2.VideoCapture(0)

print("Camera opened:", camera.isOpened())

if not camera.isOpened():
    print("Could not open camera.")
    exit()

print("Preview starting. Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    cv2.imshow("HANDSPELL CAMERA TEST", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Test finished.")