import cv2
import numpy as np
import subprocess
import os
import uuid
import pandas as pd
import shutil
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Directory Setup
# ---------------------------------------------------------------------------

def ensure_dirs():
    for d in ["data/temp_processing", "outputs/gui_results"]:
        os.makedirs(d, exist_ok=True)


def get_session_work_dir():
    session_id = str(uuid.uuid4())[:8]
    work_dir = f"data/temp_processing/session_{session_id}"
    os.makedirs(work_dir, exist_ok=True)
    return work_dir


def clear_old_sessions(keep_latest=2):
    base = "data/temp_processing"
    if not os.path.exists(base):
        return
    sessions = sorted(
        [d for d in os.listdir(base) if d.startswith("session_")],
        key=lambda d: os.path.getmtime(os.path.join(base, d))
    )
    for old in sessions[:-keep_latest]:
        shutil.rmtree(os.path.join(base, old), ignore_errors=True)


# ---------------------------------------------------------------------------
# Reference & Grid
# ---------------------------------------------------------------------------

def create_frame_indexed_preview(video_path, output_path):
    if not video_path:
        return None
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        label = f"FRAME: {count}"
        cv2.putText(frame, label, (52, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 5)
        cv2.putText(frame, label, (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 2)
        out.write(frame)
        count += 1
    cap.release()
    out.release()
    return output_path


def draw_grid(image, step=50):
    img = image.copy()
    h, w, _ = img.shape
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), (180, 180, 180), 1)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), (180, 180, 180), 1)
    return img


def extract_frame_at_index(video_path, frame_index):
    if not video_path:
        return None, []
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ret, frame = cap.read()
    cap.release()
    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        grid_img = draw_grid(frame_rgb, step=50)
        cv2.putText(grid_img, f"ID: {int(frame_index)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        return grid_img, []
    return None, []


def format_keyboxes_display(multi_state):
    if not multi_state:
        return "No objects added."
    lines = []
    for obj_id, data in multi_state.items():
        box = data["box"]
        s, e = int(data["start_f"]), int(data["end_f"])
        lines.append(
            f"📦 {obj_id} [{s}→{e}]\n"
            f"  └─ Key {int(box[0])}: ({box[1]},{box[2]}) to ({box[3]},{box[4]})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Processing Pipeline
# ---------------------------------------------------------------------------

def split_video_segment(video_path, start_f, end_f, output_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    start_t = start_f / fps
    dur = (end_f - start_f) / fps
    cmd = [
        'ffmpeg', '-y', '-ss', str(start_t), '-i', video_path,
        '-t', str(dur), '-c:v', 'libx264', '-crf', '18',
        '-pix_fmt', 'yuv420p', output_path
    ]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def _run_single_ostrack(seg_path, box, output_dir, obj_id):
    os.makedirs(output_dir, exist_ok=True)
    csv_p = os.path.join(output_dir, f"key_{obj_id}.csv")
    pd.DataFrame(
        [("seg", 1, box[1], box[2], box[3], box[4])],
        columns=['video_name', 'frame_id', 'x1', 'y1', 'x2', 'y2']
    ).to_csv(csv_p, index=False)
    scratch = os.path.join(output_dir, f"scratch_{obj_id}")
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    os.makedirs(scratch)
    cmd = [
        'python', '-m', 'video_eraser.tracking.ostrack_runner',
        '--video', seg_path,
        '--keybox_csv', csv_p,
        '--keybox_frame', '1',
        '--ostrack_root', 'third_party/OSTrack',
        '--tracker_param', 'vitb_384_mae_ce_32x4_ep300',
        '--output_dir', scratch
    ]
    subprocess.run(cmd, capture_output=True)
    v_stem = Path(seg_path).stem
    cand = os.path.join(scratch, f"{v_stem}_ostrack.txt")
    res_file = (
        cand if os.path.exists(cand)
        else (os.path.join(scratch, os.listdir(scratch)[0]) if os.listdir(scratch) else None)
    )
    unique_res = os.path.join(output_dir, f"track_{obj_id}.txt")
    if res_file:
        shutil.move(res_file, unique_res)
        shutil.rmtree(scratch, ignore_errors=True)
        return unique_res
    shutil.rmtree(scratch, ignore_errors=True)
    return None


def run_ostrack_per_object(video_path, multi_state, work_dir):
    track_info = {}
    tracks_dir = os.path.join(work_dir, "tracks")
    os.makedirs(tracks_dir, exist_ok=True)

    for obj_id, data in multi_state.items():
        s, e, box = int(data["start_f"]), int(data["end_f"]), data["box"]
        if box[0] < s or box[0] > e:
            print(f"⚠️ Keyframe for {obj_id} outside start/end range, skipping")
            continue
        seg_path = os.path.join(work_dir, f"seg_{obj_id}.mp4")
        if split_video_segment(video_path, s, e, seg_path):
            t_file = _run_single_ostrack(seg_path, box, tracks_dir, obj_id)
            if t_file:
                track_info[obj_id] = {
                    "track_file": t_file,
                    "seg_path": seg_path,
                    "start_f": s,
                    "end_f": e
                }
                print(f"✅ Tracked {obj_id} -> {t_file}")
            else:
                print(f"❌ Tracking failed for {obj_id}")

    return track_info


def run_sam2_single(seg_path, track_file, output_mask_path):
    cmd = [
        'python', '-m', 'video_eraser.segmentation.sam2_mask_generator',
        '--video', seg_path,
        '--output_mask', output_mask_path,
        '--model_id', 'facebook/sam2-hiera-small',
        '--track_file', track_file
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[SAM2 STDERR for {track_file}]:\n{result.stderr[-2000:]}")
    return result.returncode == 0


def combine_masks(mask_paths_with_offsets, total_frames, frame_size, output_mask_path, fps):
    w, h = frame_size
    out = cv2.VideoWriter(output_mask_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    frame_masks = {}
    for mask_path, start_offset, end_offset in mask_paths_with_offsets:
        cap = cv2.VideoCapture(mask_path)
        f_idx = start_offset
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if f_idx not in frame_masks:
                frame_masks[f_idx] = np.zeros((h, w), dtype=np.uint8)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_masks[f_idx] = cv2.bitwise_or(frame_masks[f_idx], gray)
            f_idx += 1
        cap.release()
    for i in range(total_frames):
        if i in frame_masks:
            mask = cv2.cvtColor(frame_masks[i], cv2.COLOR_GRAY2BGR)
        else:
            mask = np.zeros((h, w, 3), dtype=np.uint8)
        out.write(mask)
    out.release()
    return output_mask_path


def build_full_segment_and_mask(video_path, multi_state, track_info, work_dir):
    g_start = min(int(d["start_f"]) for d in multi_state.values())
    g_end = max(int(d["end_f"]) for d in multi_state.values())
    full_seg = os.path.join(work_dir, "full_seg.mp4")
    split_video_segment(video_path, g_start, g_end, full_seg)

    cap = cv2.VideoCapture(full_seg)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    masks_dir = os.path.join(work_dir, "masks")
    os.makedirs(masks_dir, exist_ok=True)
    m_offsets = []

    for oid, info in track_info.items():
        m_path = os.path.join(masks_dir, f"mask_{oid}.mp4")
        if run_sam2_single(info["seg_path"], info["track_file"], m_path):
            start_offset = info["start_f"] - g_start
            end_offset = start_offset + (info["end_f"] - info["start_f"])
            m_offsets.append((m_path, start_offset, end_offset))

    c_mask = os.path.join(work_dir, "combined_mask.mp4")
    combine_masks(m_offsets, total_frames, (w, h), c_mask, fps)

    # Re-encode combined_mask to exactly match full_seg FPS using ffmpeg
    c_mask_fixed = os.path.join(work_dir, "combined_mask_fixed.mp4")
    subprocess.run([
        'ffmpeg', '-y', '-i', c_mask,
        '-vf', f'fps={fps}',
        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', c_mask_fixed
    ], capture_output=True)

    return full_seg, c_mask_fixed, g_start, g_end


def run_diffueraser(video_path, mask_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    cmd = [
        'python', '-m', 'video_eraser.diffueraser.runner',
        '--diffueraser_root', 'third_party/DiffuEraser',
        '--video', video_path,
        '--mask', mask_path,
        '--save_path', output_dir,
        '--video_length', str(count)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[DiffuEraser STDERR]:\n{result.stderr[-3000:]}")
    res = os.path.join(output_dir, 'diffueraser_result.mp4')
    return res if os.path.exists(res) else None


def stitch_videos(original, processed, start_f, end_f, output):
    cap = cv2.VideoCapture(original)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    s_t, e_t = start_f / fps, end_f / fps
    temp = os.path.join("data/temp_processing", f"stitch_{int(time.time())}")
    os.makedirs(temp, exist_ok=True)

    def to_ts(f, name, ss=None, t=None):
        out = os.path.join(temp, f"{name}.ts")
        cmd = ['ffmpeg', '-y']
        if ss:
            cmd += ['-ss', str(ss)]
        cmd += ['-i', f]
        if t:
            cmd += ['-t', str(t)]
        cmd += [
            '-vf', f'fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-an', '-f', 'mpegts', out
        ]
        subprocess.run(cmd, capture_output=True)
        return out

    parts = []
    if s_t > 0.1:
        parts.append(to_ts(original, "p1", t=s_t))
    parts.append(to_ts(processed, "p2"))
    if (total / fps - e_t) > 0.1:
        parts.append(to_ts(original, "p3", ss=e_t))

    success = subprocess.run(
        ['ffmpeg', '-y', '-i', f'concat:{"|".join(parts)}', '-c', 'copy', output],
        capture_output=True
    ).returncode == 0
    shutil.rmtree(temp, ignore_errors=True)
    return success


def extract_tracking_preview_frames(video_path, track_info, work_dir, output_dir):
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    if not track_info:
        return []

    COLORS = [
        (0, 255, 0),
        (0, 255, 255),
        (255, 0, 255),
        (255, 128, 0),
    ]

    all_tracks = {}
    for i, (oid, info) in enumerate(track_info.items()):
        try:
            data = np.loadtxt(info["track_file"], delimiter='\t')
            if data.ndim == 1:
                data = data[np.newaxis, :]
            all_tracks[oid] = {
                "data": data,
                "color": COLORS[i % len(COLORS)],
                "start_f": info["start_f"],
                "end_f": info["end_f"],
            }
        except Exception as e:
            print(f"⚠️ Could not load track for {oid}: {e}")

    full_seg = os.path.join(work_dir, "full_seg.mp4")
    if not os.path.exists(full_seg):
        full_seg = list(track_info.values())[0]["seg_path"]

    g_start = min(info["start_f"] for info in track_info.values())

    cap = cv2.VideoCapture(full_seg)
    paths = []
    abs_f = g_start
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for oid, tdata in all_tracks.items():
            s, e = tdata["start_f"], tdata["end_f"]
            if s <= abs_f <= e:
                local_idx = abs_f - s
                if local_idx < len(tdata["data"]):
                    x, y, w, h = tdata["data"][local_idx].astype(int)
                    color = tdata["color"]
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                    cv2.putText(frame, oid, (x, max(y - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        p = os.path.join(output_dir, f"f_{abs_f:04d}.png")
        cv2.imwrite(p, frame)
        paths.append(p)
        abs_f += 1
    cap.release()
    return paths

def extract_mask_keyframes(full_seg_path, combined_mask_path, output_dir, n=5):
    """
    Extracts n evenly spaced frames from the segment.
    Each frame shows the original with the SAM mask contour overlaid.
    Returns list of (frame_index, numpy_rgb_image) tuples.
    """
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    cap_orig = cv2.VideoCapture(full_seg_path)
    cap_mask = cv2.VideoCapture(combined_mask_path)
    total = int(cap_orig.get(cv2.CAP_PROP_FRAME_COUNT))

    indices = [int(i * (total - 1) / (n - 1)) for i in range(n)]
    results = []

    for idx in indices:
        cap_orig.set(cv2.CAP_PROP_POS_FRAMES, idx)
        cap_mask.set(cv2.CAP_PROP_POS_FRAMES, idx)

        ret_o, orig = cap_orig.read()
        ret_m, mask = cap_mask.read()
        if not ret_o or not ret_m:
            continue

        gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        # Red fill overlay where mask is active
        overlay = orig.copy()
        overlay[binary > 0] = (0, 0, 180)
        blended = cv2.addWeighted(orig, 0.55, overlay, 0.45, 0)

        # White contour on top so the silhouette edge is crisp
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, (255, 255, 255), 2)

        # Label the frame index
        cv2.putText(blended, f"frame {idx}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        out_path = os.path.join(output_dir, f"maskcheck_{idx:04d}.png")
        cv2.imwrite(out_path, blended)
        results.append((idx, cv2.cvtColor(blended, cv2.COLOR_BGR2RGB), out_path))

    cap_orig.release()
    cap_mask.release()
    return results
