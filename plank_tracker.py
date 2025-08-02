from base_exercise_tracker import BaseExerciseTracker
import cv2

class PlankTracker(BaseExerciseTracker):
    def __init__(self):
        super().__init__("plank")
        self.primary_joints = [11, 12, 23, 24]
        self.secondary_joints = [13, 14, 25, 26, 27, 28]
        self.angle_definitions = {
            11: (13, 23), 12: (14, 24),
            23: (11, 25), 24: (12, 26)
        }
        self.good_form_time = 0

    def update_rep_count(self, landmarks, angles):
        if all(id in angles for id in [11, 12, 23, 24]):
            shoulder_angle = (angles[11] + angles[12]) / 2
            hip_angle = (angles[23] + angles[24]) / 2
            if 160 < shoulder_angle < 200 and 160 < hip_angle < 200:
                self.good_form_time += 1
        self.rep_count = self.good_form_time / self.fps if self.fps > 0 else 0

    def process_exercise_frame(self, frame, landmarks, angles):
        pass

    def process_frame(self, frame):
        frame = super().process_frame(frame)
        if self.fps > 0:
            time_in_seconds = self.frame_count / self.fps
            cv2.putText(frame, f"Time: {time_in_seconds:.1f}s", 
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Good Form: {self.rep_count:.1f}s", 
                        (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return frame