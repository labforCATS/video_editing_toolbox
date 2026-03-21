import gradio as gr
import cv2
import numpy as np
import subprocess
import os
import pandas as pd
import shutil
import time
from pathlib import Path

# --------------------------
# Utility: Grid Overlay
# --------------------------
def draw_grid(image, step=50):
    img = image.copy()
    h, w, _ = img.shape
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), (200, 200, 200), 1)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), (200, 200, 200), 1)
    return img

# --------------------------
# Model Runners
# --------------------------
def split_video_segment(video_path, start_time, end_time, output_path):
    duration = end_time - start_time
    cmd = ['ffmpeg', '-y', '-ss', str(start_time), '-i', video_path, '-t', str(duration),
           '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', output_path]
    return subprocess.run(cmd, capture_output=True).returncode == 0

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

def run_ostrack(video_path, keybox_csv, output_dir):
    cmd = ['python', '-m', 'video_eraser.tracking.ostrack_runner', '--video', video_path,
           '--keybox_csv', keybox_csv, '--keybox_frame', '1', '--ostrack_root', 'third_party/OSTrack',
           '--tracker_param', 'vitb_384_mae_ce_32x4_ep300', '--output_dir', output_dir]
    subprocess.run(cmd, capture_output=True)
    track_file = os.path.join(output_dir, f"{Path(video_path).stem}_ostrack.txt")
    return track_file if os.path.exists(track_file) else None


def create_tracking_preview(video_path, track_file, output_preview_path):
    """
    Draw bounding boxes on video to show tracking results
    Returns path to preview video
    """
    if not os.path.exists(track_file):
        return None

    # Read tracking data
    track_data = np.loadtxt(track_file, delimiter='\t')

    # Open video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_preview_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Get bounding box for this frame
        if frame_idx < len(track_data):
            x, y, w, h = track_data[frame_idx].astype(int)

            # Draw green rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)

            # Add frame number
            cv2.putText(frame, f"Frame {frame_idx+1}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()

    return output_preview_path if os.path.exists(output_preview_path) else None

def run_sam2(video_path, track_file, output_mask_path, frames_dir):
    if not track_file: return False
    cmd = ['python', '-m', 'video_eraser.segmentation.sam2_mask_generator', '--video', video_path,
           '--track_file', track_file, '--output_mask', output_mask_path, '--frames_dir', frames_dir,
           '--model_id', 'facebook/sam2-hiera-small']
    return subprocess.run(cmd, capture_output=True).returncode == 0

def run_diffueraser(video_path, mask_path, output_dir, video_length):
    if not os.path.exists(mask_path): return None
    cmd = ['python', '-m', 'video_eraser.diffueraser.runner', '--diffueraser_root', 'third_party/DiffuEraser',
           '--video', video_path, '--mask', mask_path, '--save_path', output_dir,
           '--video_length', str(video_length), '--max_img_size', '960']
    subprocess.run(cmd, capture_output=True)
    res = os.path.join(output_dir, 'diffueraser_result.mp4')
    return res if os.path.exists(res) else None

# --------------------------
# SILENT STITCHING (The Fix)
# --------------------------
def stitch_videos(original_video, processed_segment, start_time, end_time, output_path):
    if processed_segment is None: return False
    try:
        temp_dir = f"temp_stitch_{int(time.time())}"
        if os.path.exists(temp_dir): shutil.rmtree(temp_dir)
        os.makedirs(temp_dir)

        cap = cv2.VideoCapture(original_video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        cap.release()

        def to_ts(input_file, name, ss=None, t=None):
            out_ts = os.path.join(temp_dir, f"{name}.ts")
            cmd = ['ffmpeg', '-y']
            if ss is not None: cmd += ['-ss', str(ss)]
            cmd += ['-i', input_file]
            if t is not None: cmd += ['-t', str(t)]
            cmd += ['-vf', f'fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2',
                    '-c:v', 'libx264', '-an', '-f', 'mpegts', out_ts]
            subprocess.run(cmd, capture_output=True)
            return out_ts

        ts_files = []
        if start_time > 0.1: ts_files.append(to_ts(original_video, "p1", t=start_time))
        ts_files.append(to_ts(processed_segment, "p2"))
        if (duration - end_time) > 0.1: ts_files.append(to_ts(original_video, "p3", ss=end_time))

        concat_val = "|".join(ts_files)
        final_cmd = ['ffmpeg', '-y', '-i', f'concat:{concat_val}', '-c', 'copy', output_path]

        success = subprocess.run(final_cmd, capture_output=True).returncode == 0
        shutil.rmtree(temp_dir, ignore_errors=True)
        return success
    except Exception as e:
        print(f"Stitch Error: {e}")
        return False

# --------------------------
# UI Logic
# --------------------------
def extract_frame(video_path, timestamp):
    if not video_path: return None, []
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(timestamp * cap.get(cv2.CAP_PROP_FPS)))
    ret, frame = cap.read()
    cap.release()
    if ret: return draw_grid(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), []
    return None, []

def record_click(frame, clicks, evt: gr.SelectData):
    if frame is None: return clicks, frame
    clicks.append(evt.index)
    if len(clicks) > 2: clicks = clicks[-2:]
    frame_copy = frame.copy()
    for i, (px, py) in enumerate(clicks):
        cv2.circle(frame_copy, (px, py), 8, (255,0,0) if i==0 else (0,255,0), -1)
    if len(clicks) == 2: cv2.rectangle(frame_copy, clicks[0], clicks[1], (0,255,0), 3)
    return clicks, frame_copy

def process_video(video_file, start_time, end_time, clicks):
    if not video_file or len(clicks) < 2:
        yield "❌ Error: Missing input or bounding box clicks.", None
        return

    work_dir = "data/temp_processing"
    # CLEANUP: Start every run with a blank slate
    for d in [work_dir, "temp_stitch"]:
        if os.path.exists(d): shutil.rmtree(d, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs("outputs/gui_results", exist_ok=True)

    status = []
    try:
        status.append("📹 Step 1/6: Extracting segment...")
        yield "\n".join(status), None
        seg = os.path.join(work_dir, "seg.mp4")
        if not split_video_segment(video_file, start_time, end_time, seg):
            yield "❌ Extraction failed.", None; return

        status.append("🎯 Step 2/6: Tracking object...")
        yield "\n".join(status), None
        csv_p = os.path.join(work_dir, "key.csv")
        (x1, y1), (x2, y2) = clicks
        create_keybox_csv("seg", 1, min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2), csv_p)
        track = run_ostrack(seg, csv_p, "data/interim/tracks")
        if not track:
            yield "❌ Tracking failed. Is the object visible at the start time?", None; return

        status.append("🎭 Step 3/6: Generating masks...")
        yield "\n".join(status), None
        mask = os.path.join("data/processed/masks", "mask.mp4")
        if not run_sam2(seg, track, mask, "data/interim/masks/seg"):
            yield "❌ Mask generation failed.", None; return

        status.append("✨ Step 4/6: Inpainting (DiffuEraser)...")
        yield "\n".join(status), None
        cap = cv2.VideoCapture(seg); count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
        proc_seg = run_diffueraser(seg, mask, os.path.join(work_dir, "out"), count)
        if not proc_seg:
            yield "❌ DiffuEraser failed to process frames.", None; return

        status.append("🎬 Step 5/6: Stitching final video (Silent)...")
        yield "\n".join(status), None
        # Unique output name to prevent browser cache issues
        final = os.path.join("outputs/gui_results", f"result_{int(time.time())}.mp4")
        if stitch_videos(video_file, proc_seg, start_time, end_time, final):
            yield "\n".join(status + ["✅ SUCCESS!"]), final
        else:
            yield "❌ Stitching Failed. Check file permissions.", None

    except Exception as e:
        yield f"❌ Error: {str(e)}", None

# --------------------------
# Gradio Interface
# --------------------------
with gr.Blocks(title="Video Object Removal") as demo:
    gr.Markdown("# Video Object Removal Tool")
    gr.Markdown("**Workflow:** Upload → Draw box → Preview tracking → Add more boxes if needed → Process")
    
    click_state = gr.State([])  # Current clicks for drawing
    keyboxes_state = gr.State([])  # List of all keyboxes: [(timestamp, x1, y1, x2, y2), ...]
    current_segment = gr.State(None)  # Store segment video path
    current_track = gr.State(None)  # Store tracking file path

    with gr.Row():
        with gr.Column():
            v_in = gr.Video(label="1. Upload Video")
            with gr.Row():
                s_t = gr.Number(label="Start (s)", value=0)
                e_t = gr.Number(label="End (s)", value=5)
            ext_btn = gr.Button("Extract Frame")
            disp = gr.Image(type="numpy", label="2. Select Object (Top-Left then Bottom-Right)")
            reset = gr.Button("Reset Clicks", size="sm")
            proc_btn = gr.Button("3. Process Video", variant="primary")

        with gr.Column():
            log = gr.Textbox(label="Status Log", lines=12)
            v_out = gr.Video(label="Final Result")

    ext_btn.click(extract_frame, [v_in, s_t], [disp, click_state])
    disp.select(record_click, [disp, click_state], [click_state, disp])
    reset.click(lambda: (None, []), None, [disp, click_state])
    proc_btn.click(process_video, [v_in, s_t, e_t, click_state], [log, v_out])

demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
