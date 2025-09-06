import cv2
import numpy as np
import time

cap = cv2.VideoCapture(0)
time.sleep(2)

background = None

# No smoothing, instant update for live effect

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break
    img = np.flip(img, axis=1)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Red color range
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2

    # Stronger mask refinement for smooth invisibility
    kernel = np.ones((11, 11), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel, iterations=5)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel, iterations=4)
    red_mask = cv2.dilate(red_mask, kernel, iterations=4)

    inverse_mask = cv2.bitwise_not(red_mask)

    # Only update background when red cloth is absent
    if background is None:
        background = img.copy()
    elif np.count_nonzero(red_mask) < 500:
        background = img.copy()

    # Cloak effect: use latest clean background for red regions
    res1 = cv2.bitwise_and(background, background, mask=red_mask)
    res2 = cv2.bitwise_and(img, img, mask=inverse_mask)
    final_output = cv2.add(res1, res2)

    cv2.imshow("Live Ninja Cloak", final_output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
