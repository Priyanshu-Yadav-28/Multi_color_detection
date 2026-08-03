import cv2
import numpy as np

colorRanges = {
    "Red": [(np.array([0, 120, 70]), np.array([10, 255, 255])),
        (np.array([170, 120, 70]), np.array([180, 255, 255]))],
    "Green": [
        (np.array([36, 50, 70]), np.array([89, 255, 255]))],
    "Blue": [
        (np.array([90, 60, 60]), np.array([130, 255, 255]))],
    "Yellow": [
        (np.array([20, 100, 100]), np.array([35, 255, 255]))],
    "Orange": [
        (np.array([10, 100, 20]), np.array([20, 255, 255]))],
    "Purple": [
        (np.array([130, 50, 50]), np.array([160, 255, 255])) ],
    "White": [
        (np.array([0, 0, 200]), np.array([180, 50, 255])) ],
    "Black": [
        (np.array([0, 0, 0]), np.array([180, 255, 50])) ]
}

drawColors = {"Red": (0, 0, 255), "Green": (0, 255, 0),
    "Blue": (255, 0, 0),"Yellow": (0, 255, 255),
    "Orange": (0, 165, 255), "Purple": (255, 0, 255),
    "White": (255, 255, 255), "Black": (80, 80, 80)}

kernel = np.ones((5, 5), np.uint8)
camera = cv2.VideoCapture(0)

while True:
    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    hsvFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    foundColors = []

    for color, limits in colorRanges.items():
        mask = None

        for lower, upper in limits:
            tempMask = cv2.inRange(hsvFrame, lower, upper)

            if mask is None:
                mask = tempMask
            else:
                mask = cv2.bitwise_or(mask, tempMask)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < 1000:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(frame,
                (x, y),
                (x + w, y + h),
                drawColors[color],
                2
            )

            cv2.putText( frame, color,(x, y - 10),cv2.FONT_HERSHEY_SIMPLEX,0.7,drawColors[color],2 )

            foundColors.append(color)

    detectedColors = sorted(set(foundColors))

    cv2.putText(frame," Detected " + "  , ".join(detectedColors),(10, 30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255, 255, 255),2 )

    cv2.imshow("Multi Color Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()