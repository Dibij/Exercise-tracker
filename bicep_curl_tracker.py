from base_exercise_tracker import BaseExerciseTracker

class BicepCurlTracker(BaseExerciseTracker):
    def __init__(self):
        super().__init__("bicep_curl")
        self.primary_joints = [13, 14]
        self.secondary_joints = [11, 12, 15, 16]
        self.angle_definitions = {
            13: (11, 15),
            14: (12, 16)
        }
        self.prev_elbow_angle = 180
        self.in_curl_position = False

    def update_rep_count(self, landmarks, angles):
        if 13 in angles and 14 in angles:
            elbow_angle = (angles[13] + angles[14]) / 2
            if elbow_angle <= 40 and not self.in_curl_position:
                self.in_curl_position = True
            elif self.in_curl_position and elbow_angle >= 140:
                self.rep_count += 1
                self.in_curl_position = False
            self.prev_elbow_angle = elbow_angle

    def process_exercise_frame(self, frame, landmarks, angles):
        pass