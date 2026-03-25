# Sentio Mind Project 3 - Classroom Engagement Heatmap
import cv2
import json
import base64
import numpy as np
import mediapipe as mp
from pathlib import Path
from datetime import date
from collections import defaultdict

VIDEO_PATH = Path("video_sample_1.mov")
REPORT_HTML_OUT = Path("engagement_report.html")
OUTPUT_JSON = Path("engagement_output.json")

WINDOW_SEC = 6
SAMPLE_EVERY_N = 5
GRID_ROWS = 4
GRID_COLS = 6

# init mediapipe globally so it doesn't reload every frame
mp_face_detection = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

def estimate_gaze(face_crop: np.ndarray) -> str:
    if face_crop.size == 0: return "unknown"
    
    rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    results = mp_face_mesh.process(rgb_crop)
    if not results.multi_face_landmarks:
        return "unknown"
    
    lm = results.multi_face_landmarks[0].landmark
    
    # check pitch (looking down)
    face_height = lm[152].y - lm[10].y + 1e-6
    if (lm[1].y - lm[10].y) / face_height > 0.60: 
        return "down"
    
    # check yaw (left/right)
    eye_width = lm[133].x - lm[33].x + 1e-6
    eye_center_x = (lm[133].x + lm[33].x) / 2.0
    iris_offset = (lm[468].x - eye_center_x) / eye_width
    
    if iris_offset < -0.15: return "right"
    if iris_offset > 0.15: return "left"
    return "forward"

def estimate_eye_openness(face_crop: np.ndarray) -> float:
    if face_crop.size == 0: return 50.0
    
    rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    results = mp_face_mesh.process(rgb_crop)
    if not results.multi_face_landmarks:
        return 50.0
        
    lm = results.multi_face_landmarks[0].landmark
    h_dist = abs(lm[133].x - lm[33].x) + 1e-6
    v_dist = abs(lm[145].y - lm[159].y)
    
    openness = (((v_dist / h_dist) - 0.1) / 0.2) * 100
    return float(np.clip(openness, 0, 100))

def score_face(face_crop: np.ndarray) -> dict:
    gaze = estimate_gaze(face_crop)
    eye_openness = estimate_eye_openness(face_crop)
    
    forward_gaze = 1.0 if gaze == "forward" else 0.25
    head_pose = 1.0 if gaze == "forward" else 0.3 
    
    # baseline formula
    score = (forward_gaze * 40) + (eye_openness * 0.25) + (head_pose * 35)
    
    return {
        "score": float(np.clip(score, 0, 100)), 
        "gaze": gaze, 
        "eye_openness": eye_openness
    }

def get_zone(bbox: tuple, frame_w: int, frame_h: int) -> str:
    x, y, w, h = bbox
    cx, cy = x + (w / 2), y + (h / 2)
    
    zone_col = max(0, min(int((cx / frame_w) * GRID_COLS), GRID_COLS - 1))
    zone_row = max(0, min(int((cy / frame_h) * GRID_ROWS), GRID_ROWS - 1))
    
    return f"R{zone_row + 1}C{zone_col + 1}"

def detect_faces(frame: np.ndarray) -> list:
    # apply CLAHE to fix lighting before detection
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge((cl,a,b)), cv2.COLOR_LAB2BGR)
    
    h, w, _ = enhanced.shape
    results = mp_face_detection.process(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
    
    detections = []
    if results.detections:
        for d in results.detections:
            box = d.location_data.relative_bounding_box
            bx = max(0, int(box.xmin * w))
            by = max(0, int(box.ymin * h))
            bw = min(w - bx, int(box.width * w))
            bh = min(h - by, int(box.height * h))
            
            if bw > 10 and bh > 10:
                detections.append({"bbox": (bx, by, bw, bh), "face_crop": frame[by:by+bh, bx:bx+bw]})
                
    return detections

def process_window(frames_in_window: list, frame_w: int, frame_h: int) -> dict:
    all_scores = []
    gaze_counts = {"forward": 0, "down": 0, "left": 0, "right": 0, "unknown": 0}
    zone_scores = defaultdict(list)
    crops_for_evidence = []
    
    for idx, ts, frame in frames_in_window:
        faces = detect_faces(frame)
        for f in faces:
            metrics = score_face(f["face_crop"])
            zid = get_zone(f["bbox"], frame_w, frame_h)
            
            all_scores.append(metrics["score"])
            gaze_counts[metrics["gaze"]] += 1
            zone_scores[zid].append(metrics["score"])
            
            if len(crops_for_evidence) < 8:
                crops_for_evidence.append(f["face_crop"])
                
    spatial_avg = {f"R{r+1}C{c+1}": 0 for r in range(GRID_ROWS) for c in range(GRID_COLS)}
    for z, s in zone_scores.items():
        spatial_avg[z] = int(np.mean(s))
    
    return {
        "engagement_score": int(np.mean(all_scores)) if all_scores else 0,
        "persons_count": len(all_scores),
        "gaze_distribution": gaze_counts,
        "spatial_zones": spatial_avg,
        "face_crops": crops_for_evidence,
    }

def make_collage_b64(face_crops: list, cell: int = 60) -> str:
    if not face_crops: return ""
    resized = [cv2.resize(c, (cell, cell)) for c in face_crops if c.size > 0]
    if not resized: return ""
    
    _, buffer = cv2.imencode('.jpg', np.hstack(resized))
    return base64.b64encode(buffer).decode('utf-8')

def generate_engagement_report(windows: list, stats: dict, output_path: Path):
    heatmap_html = ""
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            zid = f"R{r+1}C{c+1}"
            score = stats['session_spatial_heatmap'].get(zid, 0)
            bg = "#22c55e" if score >= 70 else "#f59e0b" if score >= 50 else "#ef4444"
            heatmap_html += f"<div class='cell' style='background-color:{bg}'><strong>{zid}</strong><br>{score}%</div>"

    timeline_html = ""
    for w in windows:
        h = max(1, w['engagement_score'])
        color = "#22c55e" if h >= 70 else "#f59e0b" if h >= 50 else "#ef4444"
        timeline_html += f"<div class='bar-container'><div class='bar' style='height:{h}%; background-color:{color};'></div><span class='label'>{int(w['start_sec'])}s</span></div>"

    evidence_html = ""
    for w in stats['worst_3_windows']:
        img_src = f"data:image/jpeg;base64,{w['thumbnail_collage_b64']}" if w['thumbnail_collage_b64'] else ""
        img_tag = f"<img src='{img_src}'>" if img_src else "<p>No faces detected.</p>"
        evidence_html += f"<div class='evidence-card'><h4>Window {w['window_id']} ({w['start_sec']}s - {w['end_sec']}s) | Score: {w['score']}%</h4>{img_tag}</div>"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Engagement Report</title>
        <style>
            body {{ font-family: system-ui, sans-serif; background: #f9fafb; color: #111827; padding: 2rem; max-width: 1000px; margin: auto; }}
            .card {{ background: white; padding: 1.5rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 2rem; }}
            .grid {{ display: grid; grid-template-columns: repeat({GRID_COLS}, 1fr); gap: 4px; height: 300px; }}
            .cell {{ display: flex; flex-direction: column; align-items: center; justify-content: center; color: white; font-size: 14px; border-radius: 4px; text-shadow: 1px 1px 2px rgba(0,0,0,0.5); }}
            .chart {{ display: flex; align-items: flex-end; height: 200px; gap: 4px; padding-top: 20px; border-bottom: 2px solid #e5e7eb; }}
            .bar-container {{ flex: 1; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; height: 100%; }}
            .bar {{ width: 100%; border-radius: 2px 2px 0 0; min-width: 15px; transition: height 0.3s ease; }}
            .label {{ font-size: 10px; margin-top: 4px; color: #6b7280; }}
            .evidence-card {{ border: 1px solid #ef4444; padding: 10px; margin-bottom: 10px; border-radius: 4px; background: #fef2f2; }}
            .evidence-card img {{ border-radius: 4px; border: 1px solid #ccc; max-width: 100%; }}
        </style>
    </head>
    <body>
        <h1>Classroom Engagement Analysis</h1>
        <div class="card"><h2>Session Summary</h2><p><strong>Overall Score:</strong> {stats['overall_engagement_score']}%</p><p><strong>Total Persons Detected:</strong> {stats['total_persons_detected']}</p></div>
        <div class="card"><h2>Timeline Chart (Engagement %)</h2><div class="chart">{timeline_html}</div></div>
        <div class="card"><h2>Spatial Heatmap</h2><div class="grid">{heatmap_html}</div></div>
        <div class="card"><h2>Counselor Evidence (Worst 3 Windows)</h2>{evidence_html}</div>
    </body>
    </html>
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

if __name__ == "__main__":
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if total <= 0:
        print(f"Error reading {VIDEO_PATH}")
        exit(1)
        
    dur = total / fps
    frames_per_window = max(1, int(WINDOW_SEC * fps))
    windows = []
    window_buf = []
    w_start_sec = 0.0
    frame_idx = 0

    print(f"Running processing on {VIDEO_PATH}...")

    while True:
        ret, frame = cap.read()
        if not ret: break
        ts = frame_idx / fps

        if frame_idx % SAMPLE_EVERY_N == 0:
            window_buf.append((frame_idx, ts, frame.copy()))

        if (frame_idx + 1) % frames_per_window == 0 or frame_idx == total - 1:
            if window_buf:
                res = process_window(window_buf, fw, fh)
                res.update({
                    "window_id": len(windows) + 1,
                    "start_sec": round(w_start_sec, 2),
                    "end_sec": round(ts, 2),
                })
                windows.append(res)
            window_buf = []
            w_start_sec = ts + 1 / fps

        frame_idx += 1
    cap.release()

    if not windows: exit(1)

    # calc session heatmap
    zone_scores = defaultdict(list)
    for w in windows:
        for zid, score in w["spatial_zones"].items():
            if score > 0: zone_scores[zid].append(score)
                
    heatmap = {
        f"R{r+1}C{c+1}": int(np.mean(zone_scores[f"R{r+1}C{c+1}"])) if zone_scores[f"R{r+1}C{c+1}"] else 0
        for r in range(GRID_ROWS) for c in range(GRID_COLS)
    }

    scores = [w["engagement_score"] for w in windows]
    peak = max(windows, key=lambda w: w["engagement_score"])
    trough = min(windows, key=lambda w: w["engagement_score"])
    worst3 = sorted(windows, key=lambda w: w["engagement_score"])[:3]

    for w in worst3: w["thumbnail_collage_b64"] = make_collage_b64(w.get("face_crops", []))

    def clean(w): return {k: v for k, v in w.items() if k != "face_crops"}
    
    def get_dominant_gaze(w):
        gaze_dist = w.get("gaze_distribution", {})
        return max(gaze_dist, key=gaze_dist.get) if gaze_dist and sum(gaze_dist.values()) > 0 else "unknown"

    peak_clean, trough_clean = clean(peak), clean(trough)
    peak_clean["dominant_gaze"] = get_dominant_gaze(peak)
    trough_clean["dominant_gaze"] = get_dominant_gaze(trough)

    stats = {
        "_readme": "Your engagement_output.json must match this structure exactly. It slots directly into date_analysis['summary'] in the Sentio Mind pipeline. Do not add, remove, or rename any top-level key.",
        "source": "p3_classroom_engagement",
        "video": str(VIDEO_PATH),
        "date": str(date.today()),
        "session_duration_sec": round(dur, 2),
        "window_size_sec": WINDOW_SEC,
        "total_persons_detected": sum(w["persons_count"] for w in windows),
        "overall_engagement_score": int(np.mean(scores)) if scores else 0,
        "peak_window": peak_clean,
        "trough_window": trough_clean,
        "worst_3_windows": [
            {"window_id": w["window_id"], "start_sec": w["start_sec"], "end_sec": w["end_sec"], "score": w["engagement_score"], "thumbnail_collage_b64": w.get("thumbnail_collage_b64", "")}
            for w in worst3
        ],
        "time_windows": [clean(w) for w in windows],
        "session_spatial_heatmap": heatmap,
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(stats, f, indent=2)

    generate_engagement_report(windows, stats, REPORT_HTML_OUT)

    print(f"\nDone! Overall score: {stats['overall_engagement_score']}%")
    print(f"Peak at {peak['start_sec']}s, Trough at {trough['start_sec']}s")