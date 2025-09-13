import cv2
import mediapipe as mp
import numpy as np

class AirDrawingApp:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Drawing variables
        self.drawing_points = []
        self.current_color = (0, 255, 0)  # Green
        self.colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        self.color_index = 0
        self.drawing_thickness = 3
        
        # Previous position for smooth drawing
        self.prev_x, self.prev_y = 0, 0
        self.is_drawing = False
        
    def count_fingers(self, landmarks):
        """Count the number of extended fingers"""
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        finger_pips = [3, 6, 10, 14, 18]  # PIP joints
        
        fingers_up = []
        
        # Thumb (different logic because it moves horizontally)
        if landmarks[finger_tips[0]].x > landmarks[finger_pips[0]].x:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
            
        # Other fingers
        for i in range(1, 5):
            if landmarks[finger_tips[i]].y < landmarks[finger_pips[i]].y:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
                
        return fingers_up.count(1)
    
    def is_index_finger_only(self, landmarks):
        """Check if only index finger is up"""
        finger_tips = [4, 8, 12, 16, 20]
        finger_pips = [3, 6, 10, 14, 18]
        
        # Index finger up
        index_up = landmarks[finger_tips[1]].y < landmarks[finger_pips[1]].y
        
        # Other fingers down
        thumb_down = landmarks[finger_tips[0]].x < landmarks[finger_pips[0]].x
        middle_down = landmarks[finger_tips[2]].y > landmarks[finger_pips[2]].y
        ring_down = landmarks[finger_tips[3]].y > landmarks[finger_pips[3]].y
        pinky_down = landmarks[finger_tips[4]].y > landmarks[finger_pips[4]].y
        
        return index_up and thumb_down and middle_down and ring_down and pinky_down
    
    def run(self):
        cap = cv2.VideoCapture(0)
        
        # Create a canvas for drawing
        canvas = None
        
        print("Air Drawing App Started!")
        print("Controls:")
        print("- Index finger only: Draw")
        print("- Fist (no fingers): Move without drawing")
        print("- Two fingers: Change color")
        print("- Open hand (5 fingers): Clear screen")
        print("- Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            
            # Initialize canvas if not exists
            if canvas is None:
                canvas = np.zeros((h, w, 3), dtype=np.uint8)
            
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Get finger count and specific gestures
                    finger_count = self.count_fingers(hand_landmarks.landmark)
                    index_only = self.is_index_finger_only(hand_landmarks.landmark)
                    
                    # Get index finger tip position
                    index_tip = hand_landmarks.landmark[8]
                    x = int(index_tip.x * w)
                    y = int(index_tip.y * h)
                    
                    # Gesture recognition and actions
                    if index_only:
                        # Drawing mode - index finger only
                        cv2.circle(frame, (x, y), 10, self.current_color, -1)
                        
                        if self.is_drawing:
                            # Draw line from previous position
                            cv2.line(canvas, (self.prev_x, self.prev_y), (x, y), 
                                   self.current_color, self.drawing_thickness)
                        
                        self.prev_x, self.prev_y = x, y
                        self.is_drawing = True
                        
                        cv2.putText(frame, "DRAWING", (10, 30), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        
                    elif finger_count == 2:
                        # Change color - two fingers up
                        self.color_index = (self.color_index + 1) % len(self.colors)
                        self.current_color = self.colors[self.color_index]
                        self.is_drawing = False
                        
                        cv2.putText(frame, "COLOR CHANGED", (10, 30), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        
                    elif finger_count == 5:
                        # Clear screen - open hand
                        canvas = np.zeros((h, w, 3), dtype=np.uint8)
                        self.is_drawing = False
                        
                        cv2.putText(frame, "CLEARED", (10, 30), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        
                    elif finger_count == 0:
                        # Move mode - fist
                        self.is_drawing = False
                        cv2.circle(frame, (x, y), 10, (128, 128, 128), 2)
                        
                        cv2.putText(frame, "MOVE MODE", (10, 30), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 128, 128), 2)
                    
                    else:
                        self.is_drawing = False
                    
                    # Show current color
                    cv2.rectangle(frame, (w-100, 10), (w-10, 60), self.current_color, -1)
                    cv2.putText(frame, f"Fingers: {finger_count}", (10, h-20), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            else:
                self.is_drawing = False
            
            # Combine camera feed with canvas
            combined = cv2.addWeighted(frame, 0.7, canvas, 0.3, 0)
            
            cv2.imshow('Air Drawing App', combined)
            cv2.imshow('Canvas', canvas)
            
            # Exit condition
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

# Run the application
if __name__ == "__main__":
    app = AirDrawingApp()
    app.run()