import sys
import time
import cv2
import joblib
import numpy as np
import mediapipe as mp

# 1. استدعاء MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# 2. تحميل الموديل
model_path = "models/svm_landmark_pipeline.pkl"
try:
    model = joblib.load(model_path)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)

# 3. تهيئة MediaPipe Hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# 4. خريطة تحويل الحروف المتشابهة إلى أرقام في لغة الإشارة 
sign_to_number = {
    'A': '0',
    'D': '1', 'I': '1',
    'V': '2', 'K': '2',
    'W': '3',
    'B': '4',
    '5': '5', 
    'F': '9',
}

# الوضع الافتراضي للطباعة ("NUMBER" أو "LETTER" أو "BOTH")
mode = "BOTH"


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Could not access camera.")
    sys.exit(1)

print("Camera started! Press 'n' for Numbers, 'l' for Letters, 'b' for Both, 'q' to Quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        time.sleep(0.01)
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # رسم هيكل اليد
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS
            )

            # استخراج النقاط
            data_x = []
            data_y = []

            for lm in hand_landmarks.landmark:
                data_x.append(lm.x)
                data_y.append(lm.y)

            # (Normalization) 
            base_x = data_x[0]
            base_y = data_y[0]

            landmarks_list = []
            for i in range(len(data_x)):
                landmarks_list.append(data_x[i] - base_x)
                landmarks_list.append(data_y[i] - base_y)

            features = np.array(landmarks_list).reshape(1, -1)
            
            try:
                prediction = model.predict(features)[0]
                
                # تحديد طريقة عرض التوقع بناءً على الوضع المختار
                if mode == "NUMBER":
                    display_text = f"Number: {sign_to_number.get(prediction, prediction)}"
                elif mode == "LETTER":
                    display_text = f"Letter: {prediction}"
                else:  # BOTH
                    num_val = sign_to_number.get(prediction, None)
                    if num_val:
                        display_text = f"Pred: {prediction} / Num: {num_val}"
                    else:
                        display_text = f"Pred: {prediction}"

                cv2.putText(
                    frame, 
                    display_text, 
                    (30, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1.1, 
                    (0, 255, 0), 
                    3, 
                    cv2.LINE_AA
                )
            except Exception:
                pass

    # عرض الوضع الحالي أسفل الشاشة
    cv2.putText(
        frame, 
        f"Mode: {mode} (Press 'n'/'l'/'b')", 
        (30, frame.shape[0] - 20), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.6, 
        (255, 255, 255), 
        1
    )

    cv2.imshow("Sign Language Recognition", frame)

    # التحكم بالضغط على الكيبورد
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('n'):
        mode = "NUMBER"
    elif key == ord('l'):
        mode = "LETTER"
    elif key == ord('b'):
        mode = "BOTH"

cap.release()
cv2.destroyAllWindows()
hands.close()