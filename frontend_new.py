import gradio as gr
import cv2
import os
import time
from backend_new import (
    ensure_dirs,
    clear_old_sessions,
    get_session_work_dir,
    create_frame_indexed_preview,
    extract_frame_at_index,
    format_keyboxes_display,
    run_ostrack_per_object,
    build_full_segment_and_mask,
    run_diffueraser,
    stitch_videos,
    extract_tracking_preview_frames,
    extract_mask_keyframes,
)

ensure_dirs()


# --- Event Handlers ---

def on_upload(video):
    if not video:
        return None, "Waiting...", {}, "No objects.", ""
    # Clean up old sessions but leave recent ones intact
    clear_old_sessions(keep_latest=2)
    # Fresh isolated working directory for this video
    work_dir = get_session_work_dir()
    ref_path = os.path.join(work_dir, "reference.mp4")
    create_frame_indexed_preview(video, ref_path)
    cap = cv2.VideoCapture(video)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return ref_path, f"Ready. Frames: {count}", {}, "No objects added.", work_dir


def record_click(frame, clicks, evt: gr.SelectData):
    if frame is None:
        return clicks, frame
    clicks.append(evt.index)
    if len(clicks) > 2:
        clicks = clicks[-2:]
    frame_copy = frame.copy()
    for i, (px, py) in enumerate(clicks):
        color = (255, 0, 0) if i == 0 else (0, 255, 0)
        cv2.circle(frame_copy, (px, py), 8, color, -1)
    if len(clicks) == 2:
        cv2.rectangle(frame_copy, clicks[0], clicks[1], (0, 255, 0), 3)
    return clicks, frame_copy


def save_box(oid, kf, s, e, clicks, m_state):
    if len(clicks) < 2:
        return m_state, format_keyboxes_display(m_state)
    x1 = min(clicks[0][0], clicks[1][0])
    y1 = min(clicks[0][1], clicks[1][1])
    x2 = max(clicks[0][0], clicks[1][0])
    y2 = max(clicks[0][1], clicks[1][1])
    m_state[oid] = {
        "start_f": int(s),
        "end_f": int(e),
        "box": (int(kf), x1, y1, x2, y2)
    }
    return m_state, format_keyboxes_display(m_state)


def run_preview_logic(video, m_state, work_dir):
    if not video or not m_state or not work_dir:
        yield "❌ Missing input.", None, []
        return
    yield "🎯 Tracking...", None, []
    info = run_ostrack_per_object(video, m_state, work_dir)
    yield "🎞️ Generating frames...", None, []
    preview_dir = os.path.join(work_dir, "preview")
    paths = extract_tracking_preview_frames(video, info, work_dir, preview_dir)
    if paths:
        first = cv2.cvtColor(cv2.imread(paths[0]), cv2.COLOR_BGR2RGB)
        yield "✅ Preview ready.", first, paths
    else:
        yield "⚠️ No preview frames generated.", None, []


def run_track_and_mask(video, m_state, work_dir):
    if not video or not m_state or not work_dir:
        yield "❌ Missing input.", None, None, None, None, None, None, None
        return
    yield "🎯 Tracking...", None, None, None, None, None, None, None
    info = run_ostrack_per_object(video, m_state, work_dir)
    if not info:
        yield "❌ Tracking failed.", None, None, None, None, None, None, None
        return
    yield "🎭 Generating masks...", None, None, None, None, None, None, None
    full_seg, combined_mask, g_start, g_end = build_full_segment_and_mask(
        video, m_state, info, work_dir
    )
    yield "🖼️ Extracting keyframes...", None, None, None, None, None, None, None
    preview_dir = os.path.join(work_dir, "mask_keyframes")
    keyframes = extract_mask_keyframes(full_seg, combined_mask, preview_dir, n=5)
    imgs = [img for (_, img, _) in keyframes]
    while len(imgs) < 5:
        imgs.append(None)
    yield "✅ Check mask coverage below.", imgs[0], imgs[1], imgs[2], imgs[3], imgs[4], combined_mask, (full_seg, g_start, g_end)



def run_inpaint(video, work_dir, combined_mask, seg_info):
    if not combined_mask or not seg_info:
        yield "❌ Run masking step first.", None
        return
    full_seg, g_start, g_end = seg_info
    yield "✨ Inpainting...", None
    inpaint_out = os.path.join(work_dir, "inpaint_out")
    inpainted = run_diffueraser(full_seg, combined_mask, inpaint_out)
    if not inpainted:
        yield "❌ Inpainting failed.", None
        return
    yield "🎬 Stitching...", None
    out_path = f"outputs/gui_results/final_{int(time.time())}.mp4"
    if stitch_videos(video, inpainted, g_start, g_end, out_path):
        yield "✅ Done!", out_path
    else:
        yield "❌ Stitch failed.", None


"""def run_final_process(video, m_state, work_dir):
    if not video or not m_state or not work_dir:
        yield "❌ Error: missing video or object definitions.", None
        return
    yield "🎭 Step 1/4: Tracking...", None
    info = run_ostrack_per_object(video, m_state, work_dir)
    if not info:
        yield "❌ Tracking failed — check keyframe/range settings.", None
        return
    yield "🎭 Step 2/4: Masking...", None
    full, mask, s, e = build_full_segment_and_mask(video, m_state, info, work_dir)
    yield "✨ Step 3/4: AI Inpainting...", None
    inpaint_out = os.path.join(work_dir, "inpaint_out")
    inpainted = run_diffueraser(full, mask, inpaint_out)
    if not inpainted:
        yield "❌ Inpainting failed.", None
        return
    yield "🎬 Step 4/4: Stitching...", None
    out_path = f"outputs/gui_results/final_{int(time.time())}.mp4"
    if stitch_videos(video, inpainted, s, e, out_path):
        yield "✅ Done! Final video ready.", out_path
    else:
        yield "❌ Stitching failed.", None
"""

def scrub_preview(idx, paths):
    if not paths or int(idx) >= len(paths):
        return None
    img = cv2.imread(paths[int(idx)])
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --- UI ---

with gr.Blocks(title="Surgical Video Eraser") as demo:
    gr.Markdown("# 🎞️ Surgical Video Eraser")

    # Persistent state
    m_state = gr.State({})       # object keybox definitions
    c_state = gr.State([])       # click coordinates for current box draw
    p_paths = gr.State([])       # preview frame file paths
    session_dir = gr.State("")   # isolated work dir for this upload session

    with gr.Row():
        # --- Left column: input & annotation ---
        with gr.Column(scale=1):
            v_raw = gr.Video(label="1. Upload Original Video")
            v_ref = gr.Video(label="2. Frame-Indexed Reference")

            gr.Markdown("### 🎯 Define Object to Remove")
            obj_tag = gr.Textbox(label="Object Label", value="Object_1")
            with gr.Row():
                obj_s = gr.Number(label="Segment Start Frame", value=0)
                obj_e = gr.Number(label="Segment End Frame", value=100)
            f_target = gr.Number(label="Keyframe Index", value=0)
            btn_ext = gr.Button("🖼️ Extract Keyframe")
            roi_img = gr.Image(label="Click to Draw Bounding Box", type="numpy")
            btn_save = gr.Button("💾 Save Object")
            kb_list = gr.Textbox(label="Saved Objects", interactive=False, lines=5)

        # --- Right column: preview & output ---
        with gr.Column(scale=1):
            gr.Markdown("### 🔍 Tracking Preview")
            btn_prev = gr.Button("🔍 Run Tracking Preview")
            status = gr.Textbox(label="Status", interactive=False)
            slider = gr.Slider(label="Scrub Preview", minimum=0, maximum=0, step=1, value=0)
            p_img = gr.Image(label="Preview Frame")

            mask_path_state = gr.State(None)
            seg_info_state  = gr.State(None)
            gr.Markdown("### 🎭 Step 2: Check Mask Coverage")
            btn_mask = gr.Button("🎭 Run Tracking + Masking")
            mask_status = gr.Textbox(label="Mask Status", interactive=False)
            with gr.Row():
                mask_img1 = gr.Image(label="Frame 1", type="numpy")
                mask_img2 = gr.Image(label="Frame 2", type="numpy")
                mask_img3 = gr.Image(label="Frame 3", type="numpy")
                mask_img4 = gr.Image(label="Frame 4", type="numpy")
                mask_img5 = gr.Image(label="Frame 5", type="numpy")
            gr.Markdown("### ⚡ Step 3: Inpaint")
            btn_inpaint = gr.Button("⚡ Looks good — run inpainting", variant="primary")
            final_status = gr.Textbox(label="Status", interactive=False)
            v_final = gr.Video(label="Final Result")

            """gr.Markdown("### ⚡ Final Processing")
            btn_final = gr.Button("⚡ START FULL REMOVAL", variant="primary")
            v_final = gr.Video(label="Final Result")"""

    # --- Wiring ---
    v_raw.upload(
        on_upload,
        inputs=[v_raw],
        outputs=[v_ref, status, m_state, kb_list, session_dir]
    )

    btn_ext.click(
        extract_frame_at_index,
        inputs=[v_raw, f_target],
        outputs=[roi_img, c_state]
    )

    roi_img.select(
        record_click,
        inputs=[roi_img, c_state],
        outputs=[c_state, roi_img]
    )

    btn_save.click(
        save_box,
        inputs=[obj_tag, f_target, obj_s, obj_e, c_state, m_state],
        outputs=[m_state, kb_list]
    )

    btn_prev.click(
        run_preview_logic,
        inputs=[v_raw, m_state, session_dir],
        outputs=[status, p_img, p_paths]
    ).then(
        lambda p: gr.Slider(maximum=max(len(p) - 1, 0), value=0),
        inputs=[p_paths],
        outputs=[slider]
    )

    slider.change(
        scrub_preview,
        inputs=[slider, p_paths],
        outputs=[p_img]
    )

    btn_mask.click(
    run_track_and_mask,
    inputs=[v_raw, m_state, session_dir],
    outputs=[mask_status, mask_img1, mask_img2, mask_img3, mask_img4, mask_img5,
             mask_path_state, seg_info_state])

    btn_inpaint.click(
    run_inpaint,
    inputs=[v_raw, session_dir, mask_path_state, seg_info_state],
    outputs=[final_status, v_final])


    """btn_final.click(
        run_final_process,
        inputs=[v_raw, m_state, session_dir],
        outputs=[status, v_final]
    )"""


if __name__ == "__main__":
    demo.launch(share=True)
