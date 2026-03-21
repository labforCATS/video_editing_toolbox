import pandas as pd
import numpy as np
import cv2
import os

# Test 1: Multi-keybox CSV function
def create_keybox_csv(keyboxes_list, output_csv_path):
    """
    Create CSV from list of keyboxes
    keyboxes_list: [(video_name, frame_id, x1, y1, x2, y2), ...]
    """
    data = {
        'video_name': [k[0] for k in keyboxes_list],
        'frame_id': [k[1] for k in keyboxes_list],
        'x1': [k[2] for k in keyboxes_list],
        'y1': [k[3] for k in keyboxes_list],
        'x2': [k[4] for k in keyboxes_list],
        'y2': [k[5] for k in keyboxes_list]
    }
    pd.DataFrame(data).to_csv(output_csv_path, index=False)
    return True

# Test with multiple keyboxes
keyboxes = [
    ("seg", 1, 100, 200, 300, 400),    # Frame 1
    ("seg", 50, 80, 180, 350, 450),    # Frame 50
    ("seg", 100, 90, 190, 360, 460)    # Frame 100
]

print("Testing multi-keybox CSV creation...")
create_keybox_csv(keyboxes, "test_keyboxes.csv")

# Read it back to verify
df = pd.read_csv("test_keyboxes.csv")
print("\n✓ CSV created successfully!")
print(df)
print(f"\n✓ Number of keyboxes: {len(df)}")

# Cleanup
os.remove("test_keyboxes.csv")
print("\n✓ All tests passed!")
