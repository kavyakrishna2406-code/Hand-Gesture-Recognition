import cv2
import mediapipe as mp

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)

def count_fingers(hand_landmarks, handedness):
    lm = hand_landmarks.landmark

    fingers = []

    # Thumb detection
    if handedness == "Right":
        if lm[4].x < lm[3].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if lm[4].x > lm[3].x:
            fingers.append(1)
        else:
            fingers.append(0)

    # Index, middle, ring and little fingers
    for tip in [8, 12, 16, 20]:
        if lm[tip].y < lm[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)


while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    total_fingers = 0

    if results.multi_hand_landmarks:

        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            handedness = results.multi_handedness[i].classification[0].label

            total_fingers = count_fingers(
                hand_landmarks,
                handedness
            )

            cv2.putText(
                frame,
                f"Fingers Detected: {total_fingers}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3
            )

    else:
        cv2.putText(
            frame,
            "No Hand Detected",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow("Real-Time Finger Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()