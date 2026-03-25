# 📊 Classroom Engagement Heatmap & Group Analysis

**Sentio Mind · POC Assignment · Project 3**

---

## 👤 Candidate Details

* **Name:** Prabhat Kumar
* **Roll Number:** 23MA10046
* **GitHub Repo:** https://github.com/Prabhat-190/sentio-mind
* **Branch:** Prabhat_23MA10046

---

## 🧠 Project Overview

This project builds a **classroom-level engagement analytics system** using computer vision.

While Sentio Mind focuses on individual tracking, this solution provides a **macro-level understanding of the entire classroom**, including:

* 📈 Engagement trends over time
* 🔥 Spatial heatmap of attention across seats
* ⚠️ Identification of low-engagement windows
* 👁️ Gaze behavior distribution

---

## ⚙️ Technical Approach

### 🎯 Engagement Scoring

For each detected face within a 6-second window:

[
\text{Engagement Score} = (forward_gaze \times 40) + (eye_openness \times 0.25) + (head_pose \times 35)
]

**Components:**

* **Forward Gaze:**

  * 1.0 → looking forward
  * 0.25 → otherwise

* **Eye Openness:**

  * Scaled between 0–100 using facial landmarks

* **Head Pose:**

  * 1.0 → facing camera
  * 0.3 → otherwise

---

### 🗺️ Spatial Mapping

The classroom is divided into a **4 × 6 grid**.

Each detected face is mapped to a zone:

```
zone_col = int((x / frame_width) * 6)
zone_row = int((y / frame_height) * 4)
zone_id  = f"R{row+1}C{col+1}"
```

This enables:

* Seat-wise engagement tracking
* Identification of consistently disengaged zones

---

## 📦 Deliverables

| File                     | Description                                                     |
| ------------------------ | --------------------------------------------------------------- |
| `solution.py`            | Core processing pipeline using OpenCV & MediaPipe               |
| `engagement_output.json` | Structured analytics output (time-series + heatmap + gaze data) |
| `engagement_report.html` | Offline dashboard with charts, heatmap, and evidence            |
| `demo.mp4`               | < 2 min demo showing execution and outputs                      |

---

## 🚀 How to Run

```bash
pip install opencv-python mediapipe numpy pillow
python3 solution.py
```

Ensure the video file is present:

```
video_sample_1.mov
```

---

## 📊 Output Features

* 📈 **Time-series engagement graph** (every 6 seconds)
* 🔥 **4×6 spatial heatmap**
* 📉 **Worst 3 engagement windows** with visual evidence
* 👁️ **Gaze distribution analysis**

---

## 🎥 Demo

The demo video (`demo.mp4`) demonstrates:

* Script execution
* Generated JSON output
* Interactive HTML dashboard

---

## 🔗 Submission Details

* **Repository:** https://github.com/Prabhat-190/sentio-mind
* **Branch:** Prabhat_23MA10046
* **Submission Method:** Pull Request

---

## 💡 Notes

* Fully offline solution (no CDN dependencies)
* Compatible with Python 3.9+
* Designed for scalability across long classroom sessions

---

## ✅ Status

✔️ End-to-end pipeline implemented
✔️ JSON schema compliant
✔️ Visualization dashboard working
✔️ Demo recorded

---

> 🚀 This project demonstrates applied computer vision for real-world classroom analytics using scalable and interpretable methods.
