from base_exercise_tracker import BaseExerciseTracker
import cv2
import numpy as np

class SquatTracker(BaseExerciseTracker):
    def __init__(self):
        super().__init__("squat")
        self.primary_joints = [11, 12, 23, 24, 25, 26]
        self.secondary_joints = [13, 14, 15, 16, 27, 28]
        self.angle_definitions = {
            25: (23, 27),
            26: (24, 28)
        }
        
        # Initialize all variables
        self.in_down_position = False
        self.rep_count = 0
        self.initial_hip_y = None
        self.down_threshold = None
        self.up_threshold = None
        self.frame_count = 0
        self.calibration_frames = 10  # Number of frames to average for initial position

    def update_rep_count(self, landmarks, angles):
        """Simplified rep counter with proper initialization checks"""
        # Skip if no landmarks
        if not landmarks or 23 not in landmarks or 24 not in landmarks:
            return

        # Get current hip position
        left_hip = np.array(landmarks[23])
        right_hip = np.array(landmarks[24])
        hip_mid = (left_hip + right_hip) / 2
        current_hip_y = hip_mid[1]

        # Calibration phase - average initial position over several frames
        if self.initial_hip_y is None:
            if not hasattr(self, 'hip_samples'):
                self.hip_samples = []
            
            self.hip_samples.append(current_hip_y)
            self.frame_count += 1
            
            # After collecting enough samples, set thresholds
            if self.frame_count >= self.calibration_frames:
                self.initial_hip_y = np.mean(self.hip_samples)
                self.down_threshold = self.initial_hip_y + 40  # pixels down for squat
                self.up_threshold = self.initial_hip_y + 15    # near standing
                print(f"Calibration complete - Initial Y: {self.initial_hip_y:.1f}")
            return

        # Only count reps after calibration
        if self.down_threshold is None or self.up_threshold is None:
            return

        # State machine for rep counting
        if not self.in_down_position:
            if current_hip_y > self.down_threshold:
                self.in_down_position = True
        else:
            if current_hip_y < self.up_threshold:
                self.rep_count += 1
                self.in_down_position = False
                print(f"Rep #{self.rep_count} completed")

    def get_knee_angles(self, landmarks, angles):
        """Get and validate knee angles"""
        try:
            left_angle = angles.get(25, 180)
            right_angle = angles.get(26, 180)
            
            if left_angle == 180 and 23 in landmarks and 25 in landmarks and 27 in landmarks:
                left_angle = self.calculate_angle(landmarks[23], landmarks[25], landmarks[27])
            if right_angle == 180 and 24 in landmarks and 26 in landmarks and 28 in landmarks:
                right_angle = self.calculate_angle(landmarks[24], landmarks[26], landmarks[28])
            
            valid_angles = []
            if 0 < left_angle < 180: 
                valid_angles.append(left_angle)
            if 0 < right_angle < 180: 
                valid_angles.append(right_angle)
                
            if not valid_angles:
                return None, None, None
                
            return left_angle, right_angle, sum(valid_angles) / len(valid_angles)
        except:
            return None, None, None

    def process_exercise_frame(self, frame, landmarks, angles):
        """Handle visualization"""
        try:
            self.draw_vertical_movement(frame, landmarks)
            self.draw_knee_angles(frame, landmarks, angles)
            self.draw_rep_count(frame)
        except Exception as e:
            print(f"Visualization error: {e}")

    def draw_vertical_movement(self, frame, landmarks):
        """Draw hip movement visualization"""
        if not landmarks or 23 not in landmarks or 24 not in landmarks:
            return
            
        try:
            hip_y = int((landmarks[23][1] + landmarks[24][1]) / 2)
            cv2.line(frame, (0, hip_y), (frame.shape[1], hip_y), (0, 255, 255), 2)
            
            if hasattr(self, 'initial_hip_y') and self.initial_hip_y is not None:
                # Draw thresholds
                cv2.line(frame, (0, int(self.down_threshold)), 
                        (frame.shape[1], int(self.down_threshold)), 
                        (0, 0, 255), 2)
                cv2.line(frame, (0, int(self.up_threshold)), 
                        (frame.shape[1], int(self.up_threshold)), 
                        (0, 255, 0), 2)
                cv2.line(frame, (0, int(self.initial_hip_y)), 
                        (frame.shape[1], int(self.initial_hip_y)), 
                        (255, 0, 0), 2)
        except:
            pass

    def draw_knee_angles(self, frame, landmarks, angles):
        """Draw knee angle visualization"""
        left_angle, right_angle, avg_angle = self.get_knee_angles(landmarks, angles)
        if avg_angle is None:
            return
            
        try:
            for joint_id, angle in [(25, left_angle), (26, right_angle)]:
                if joint_id in landmarks:
                    color = (0, 0, 255) if angle <= 90 else (0, 255, 0)
                    cv2.circle(frame, landmarks[joint_id], 15, color, 2)
                    cv2.putText(frame, f"{angle:.0f}°", 
                               (landmarks[joint_id][0] + 20, landmarks[joint_id][1]),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        except:
            pass

    def draw_rep_count(self, frame):
        """Draw rep count and state"""
        try:
            cv2.putText(frame, f"Reps: {self.rep_count}", (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            state = "Down" if self.in_down_position else "Up"
            cv2.putText(frame, f"State: {state}", (20, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        except:
            pass