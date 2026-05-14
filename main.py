from deepface import DeepFace
import cv2
import time

# Open webcam
cap = cv2.VideoCapture(0)

# Wait for camera
time.sleep(2)

# Check webcam
if not cap.isOpened():
    print("Cannot access webcam")
    exit()

while True:
    # Read frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # Flip frame
    frame = cv2.flip(frame, 1)

    try:
        # Detect emotions
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False
        )

        # DeepFace may return a list or a dict depending on the version
        if isinstance(result, list) and len(result) > 0:
            result = result[0]

        # Get all emotions
        emotions = result.get('emotion', {})

        # Get dominant emotion
        dominant_emotion = result.get('dominant_emotion', 'Unknown')

        # Display dominant emotion
        cv2.putText(
            frame,
            f"Main Emotion: {dominant_emotion}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Show all emotion scores
        y = 80

        for emotion, score in emotions.items():

            text = f"{emotion}: {score:.2f}%"

            cv2.putText(
                frame,
                text,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            y += 30

    except Exception as e:
        print("Error:", e)

    # Show webcam window
    cv2.imshow("AI Emotion Detection System", frame)

    # Press ESC to close
    if cv2.waitKey(1) == 27:
        break

# Release webcam
cap.release()

# Close all windows
cv2.destroyAllWindows()