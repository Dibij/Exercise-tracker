import cv2
import mediapipe as mp
import math
import json
import numpy as np
from abc import ABC, abstractmethod

class BaseExerciseTracker(ABC):
    def __init__(self, exercise_type):
        self.exercise_type = exercise_type
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        self.LANDMARK_NAMES = {
            11: "left_shoulder", 12: "right_shoulder",
            13: "left_elbow", 14: "right_elbow",
            15: "left_wrist", 16: "right_wrist",
            23: "left_hip", 24: "right_hip",
            25: "left_knee", 26: "right_knee",
            27: "left_ankle", 28: "right_ankle"
        }
        
        self.rep_count = 0
        self.data = []
        self.frame_count = 0
        self.fps = 30
        self.detection_failures = 0
        self.primary_joints = []
        self.secondary_joints = []
        self.angle_definitions = {}

    def calculate_angle(self, a, b, c):
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        ba = a - b
        bc = c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)
    
    def calculate_distance(self, a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)
    
    def process_frame(self, frame):
        self.frame_count += 1
        height, width, _ = frame.shape
        current_time = self.frame_count / self.fps
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        frame_data = {
            "timestamp": round(current_time, 2),
            "exercise": self.exercise_type,
            "rep_count": self.rep_count,
            "joints": {}
        }

        if results.pose_landmarks:
            self.draw_landmarks(frame, results.pose_landmarks)
            landmarks = self.collect_landmarks(results.pose_landmarks, width, height)
            angles = self.calculate_angles(landmarks)
            
            self.update_rep_count(landmarks, angles)
            self.process_exercise_frame(frame, landmarks, angles)
            
            frame_data.update({
                "rep_count": self.rep_count,
                "joints": self.get_joint_data(landmarks, angles)
            })
        else:
            self.detection_failures += 1
            print(f"No pose detected in frame {self.frame_count}")
        
        self.data.append(frame_data)
        return frame

    def draw_landmarks(self, frame, pose_landmarks):
        mp.solutions.drawing_utils.draw_landmarks(
            frame,
            pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            mp.solutions.drawing_styles.get_default_pose_landmarks_style()
        )

    def collect_landmarks(self, pose_landmarks, width, height):
        landmarks = {}
        for id in set(self.primary_joints + self.secondary_joints):
            lm = pose_landmarks.landmark[id]
            if lm.visibility < 0.5:
                continue
            landmarks[id] = (int(lm.x * width), int(lm.y * height))
        return landmarks

    def calculate_angles(self, landmarks):
        angles = {}
        for joint_id, (prev_id, next_id) in self.angle_definitions.items():
            if joint_id in landmarks and prev_id in landmarks and next_id in landmarks:
                angles[joint_id] = self.calculate_angle(
                    landmarks[prev_id], 
                    landmarks[joint_id], 
                    landmarks[next_id]
                )
        return angles

    def get_joint_data(self, landmarks, angles):
        joint_data = {}
        for joint_id in self.primary_joints + self.secondary_joints:
            if joint_id in landmarks:
                joint_data[self.LANDMARK_NAMES[joint_id]] = {
                    "x": landmarks[joint_id][0],
                    "y": landmarks[joint_id][1],
                    "angle": round(angles.get(joint_id, 0), 1),
                    "distance": 0
                }
        return joint_data

    @abstractmethod
    def update_rep_count(self, landmarks, angles):
        pass

    @abstractmethod
    def process_exercise_frame(self, frame, landmarks, angles):
        pass

    def process_video(self, input_path, output_path, json_path):
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {input_path}")
        
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (width, height))
        
        print(f"Processing {self.exercise_type} exercise: {input_path}")
        frame_idx = 0
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
                
            processed_frame = self.process_frame(frame)
            out.write(processed_frame)
            
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"Processed frame {frame_idx}/{total_frames}")
        
        cap.release()
        out.release()
        self.pose.close()
        
        with open(json_path, 'w') as f:
            json.dump(self.data, f, indent=2)
        
        print(f"Processing complete!")
        print(f"Annotated video: {output_path}")
        print(f"Exercise data: {json_path}")
        print(f"Total reps: {self.rep_count}")