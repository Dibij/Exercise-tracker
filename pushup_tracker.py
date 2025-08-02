from base_exercise_tracker import BaseExerciseTracker
import cv2
import numpy as np

class PushupTracker(BaseExerciseTracker):
    def __init__(self):
        super().__init__("pushup")
        self.primary_joints = [11, 12, 13, 14, 15, 16, 23, 24]
        self.secondary_joints = [25, 26, 27, 28]
        self.angle_definitions = {
            13: (11, 15),
            14: (12, 16)
        }
        
        # State variables
        self.prev_shoulder_y = None
        self.in_down_position = False
        self.calibration_frames = 30
        self.calibrated = False
        
        # Calibration data
        self.initial_shoulder_y = None
        self.shoulder_range = 0
        self.torso_length = 0
        
        # Thresholds
        self.down_threshold = 0.4  # 40% of shoulder range
        self.up_threshold = 0.1    # 10% of shoulder range

    def update_rep_count(self, landmarks, angles):
        # Calibration phase
        if not self.calibrated:
            self.calibrate(landmarks)
            return
        
        # Get current shoulder position
        current_shoulder_y = self.get_shoulder_y(landmarks)
        if current_shoulder_y is None:
            return
            
        # Calculate normalized vertical displacement (0-1 range)
        vertical_displacement = abs(current_shoulder_y - self.initial_shoulder_y) / self.shoulder_range
        
        # Get elbow angles
        left_angle, right_angle, avg_angle = self.get_elbow_angles(landmarks, angles)
        if avg_angle is None:
            return
        
        # State machine for rep counting
        if not self.in_down_position:
            # Check for down position: significant downward movement + bent elbows
            if vertical_displacement > self.down_threshold and avg_angle <= 70:
                self.in_down_position = True
                print(f"Down position: disp={vertical_displacement:.2f}, angle={avg_angle:.1f}°")
        else:
            # Check for up position: returned up + straight elbows
            if vertical_displacement < self.up_threshold and avg_angle >= 160:
                self.rep_count += 1
                self.in_down_position = False
                print(f"Rep #{self.rep_count}: disp={vertical_displacement:.2f}, angle={avg_angle:.1f}°")
        
        # Update for next frame
        self.prev_shoulder_y = current_shoulder_y

    def calibrate(self, landmarks):
        """Calibrate during initial frames to establish baseline positions"""
        if 11 not in landmarks or 12 not in landmarks or 23 not in landmarks or 24 not in landmarks:
            return
            
        # Get current shoulder position
        current_shoulder_y = (landmarks[11][1] + landmarks[12][1]) / 2
        
        # Calculate torso length (shoulder to hip distance)
        shoulder_mid = np.array([(landmarks[11][0] + landmarks[12][0]) / 2, 
                                (landmarks[11][1] + landmarks[12][1]) / 2])
        hip_mid = np.array([(landmarks[23][0] + landmarks[24][0]) / 2, 
                           (landmarks[23][1] + landmarks[24][1]) / 2])
        current_torso = np.linalg.norm(shoulder_mid - hip_mid)
        
        # Initialize or update calibration data
        if self.initial_shoulder_y is None:
            self.initial_shoulder_y = current_shoulder_y
            self.min_shoulder_y = current_shoulder_y
            self.max_shoulder_y = current_shoulder_y
            self.torso_length = current_torso
        else:
            self.min_shoulder_y = min(self.min_shoulder_y, current_shoulder_y)
            self.max_shoulder_y = max(self.max_shoulder_y, current_shoulder_y)
            self.torso_length = (self.torso_length + current_torso) / 2
        
        # Complete calibration after required frames
        if self.frame_count >= self.calibration_frames:
            self.calibrated = True
            self.shoulder_range = max(50, self.max_shoulder_y - self.min_shoulder_y)  # Min 50px range
            print(f"Calibration complete:")
            print(f"- Initial shoulder Y: {self.initial_shoulder_y:.1f}")
            print(f"- Shoulder range: {self.shoulder_range:.1f}px")
            print(f"- Torso length: {self.torso_length:.1f}px")
            
    def get_shoulder_y(self, landmarks):
        """Get current shoulder Y position (average of both shoulders)"""
        if 11 in landmarks and 12 in landmarks:
            return (landmarks[11][1] + landmarks[12][1]) / 2
        return None
        
    def get_elbow_angles(self, landmarks, angles):
        """Get and validate elbow angles"""
        left_angle = angles.get(13, 180)
        right_angle = angles.get(14, 180)
        
        # Calculate angles directly if not available
        if left_angle == 180 and 11 in landmarks and 13 in landmarks and 15 in landmarks:
            left_angle = self.calculate_angle(landmarks[11], landmarks[13], landmarks[15])
        if right_angle == 180 and 12 in landmarks and 14 in landmarks and 16 in landmarks:
            right_angle = self.calculate_angle(landmarks[12], landmarks[14], landmarks[16])
        
        # Validate angles
        valid_angles = []
        if 0 < left_angle < 180: 
            valid_angles.append(left_angle)
        if 0 < right_angle < 180: 
            valid_angles.append(right_angle)
            
        if not valid_angles:
            return None, None, None
            
        avg_angle = sum(valid_angles) / len(valid_angles)
        return left_angle, right_angle, avg_angle

    def process_exercise_frame(self, frame, landmarks, angles):
        # Visual feedback
        self.draw_vertical_movement(frame, landmarks)
        self.draw_elbow_angles(frame, landmarks, angles)
        self.draw_rep_count(frame)
        
    def draw_vertical_movement(self, frame, landmarks):
        """Visualize vertical movement of shoulders"""
        if 11 in landmarks and 12 in landmarks:
            # Draw shoulder line
            shoulder_y = int((landmarks[11][1] + landmarks[12][1]) / 2)
            cv2.line(frame, (0, shoulder_y), (frame.shape[1], shoulder_y), (0, 255, 255), 2)
            
            # Draw initial position reference
            if self.calibrated:
                cv2.line(frame, (0, int(self.initial_shoulder_y)), 
                        (frame.shape[1], int(self.initial_shoulder_y)), 
                        (0, 255, 0), 1)
    
    def draw_elbow_angles(self, frame, landmarks, angles):
        """Visualize elbow angles"""
        left_angle, right_angle, avg_angle = self.get_elbow_angles(landmarks, angles)
        if avg_angle is None:
            return
            
        # Draw angles next to elbows
        for joint_id, angle in [(13, left_angle), (14, right_angle)]:
            if joint_id in landmarks:
                color = (0, 0, 255) if angle <= 70 else (0, 255, 0)
                cv2.circle(frame, landmarks[joint_id], 15, color, 2)
                cv2.putText(frame, f"{angle:.0f}°", 
                           (landmarks[joint_id][0] + 20, landmarks[joint_id][1]),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    def draw_rep_count(self, frame):
        """Display rep count and state"""
        cv2.putText(frame, f"Reps: {self.rep_count}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        state = "Down" if self.in_down_position else "Up"
        cv2.putText(frame, f"State: {state}", (20, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add vertical displacement info if calibrated
        if self.calibrated and self.prev_shoulder_y is not None:
            displacement = abs(self.prev_shoulder_y - self.initial_shoulder_y) / self.shoulder_range
            cv2.putText(frame, f"Vert: {displacement:.2f}", (20, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)