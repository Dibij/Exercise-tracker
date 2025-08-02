from pushup_tracker import PushupTracker
from squat_tracker import SquatTracker
from bicep_curl_tracker import BicepCurlTracker
from jumping_jack_tracker import JumpingJackTracker
from plank_tracker import PlankTracker

# Configuration
EXERCISE_TYPE = "squat"  # Change to desired exercise
INPUT_VIDEO = "Input/Squat/Squat.mp4"
OUTPUT_VIDEO = "Output/Squat1_annotated.mp4"
OUTPUT_JSON = "Output/Squat1_data.json"

# Create appropriate tracker
if EXERCISE_TYPE == "pushup":
    tracker = PushupTracker()
elif EXERCISE_TYPE == "squat":
    tracker = SquatTracker()
elif EXERCISE_TYPE == "bicep_curl":
    tracker = BicepCurlTracker()
elif EXERCISE_TYPE == "jumping_jack":
    tracker = JumpingJackTracker()
elif EXERCISE_TYPE == "plank":
    tracker = PlankTracker()
else:
    raise ValueError(f"Unsupported exercise: {EXERCISE_TYPE}")

# Process video
tracker.process_video(INPUT_VIDEO, OUTPUT_VIDEO, OUTPUT_JSON)