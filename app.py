import cv2
import threading
import time
import torch
import numpy as np
import os
from flask import Flask, Response, jsonify
from ultralytics import YOLO
import supervision as sv
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
from stream_loader import get_stream_url

# --- GLOBAL CONFIG ---
# Replace these with ACTUAL live YouTube links
YOUTUBE_SOURCES = [
    "https://www.youtube.com/watch?v=57w2gYXjRic", # Times Square 
    "https://www.youtube.com/watch?v=57w2gYXjRic", # Jackson Hole 
    # "https://www.youtube.com/watch?v=57w2gYXjRic", # Venice Beach 
    # "https://www.youtube.com/watch?v=57w2gYXjRic"  # Street Cam 
]

app = Flask(__name__)

# --- AI MODELS ---
print("Loading Models... this may take a minute.")

# 1. Person Tracker (YOLOv8 Nano)
person_model = YOLO('yolov8n.pt') 

# 2. Violence Detector (WITH FIX)
print("Loading Violence Model...")
violence_model_path = "yolo_small_weights.pt"

# Download logic if missing
if not os.path.exists(violence_model_path):
    print("Downloading Violence Model...")
    torch.hub.download_url_to_file(
        'https://huggingface.co/Musawer14/fight_detection_yolov8/resolve/main/yolo_small_weights.pt',
        violence_model_path
    )

violence_model = YOLO(violence_model_path)

# --- CRITICAL FIX: Disable Fusion for Older Models ---
# This prevents the "AttributeError: 'Conv' object has no attribute 'bn'"
def safe_fuse(verbose=True):
    return violence_model.model

if hasattr(violence_model.model, 'fuse'):
    violence_model.model.fuse = safe_fuse
# ---------------------------------------------------

# 3. Gender Classifier (Hugging Face Transformer)
gender_processor = ViTImageProcessor.from_pretrained('rizvandwiki/gender-classification')
gender_model = ViTForImageClassification.from_pretrained('rizvandwiki/gender-classification')

# --- CLASS: Camera Handler ---
class SmartCamera:
    def __init__(self, source_url, cam_id):
        self.id = cam_id
        self.source_url = source_url
        self.cap = None
        self.output_frame = None
        self.lock = threading.Lock()
        
        # Stats for the dashboard
        self.stats = {
            "males": 0, 
            "females": 0, 
            "status": "Safe",
            "people_count": 0
        }

        # Annotators
        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)
        self.tracker = sv.ByteTrack()
        
        # Cache for gender (don't re-classify the same ID every frame)
        self.gender_cache = {} 

    def connect(self):
        """Connects to the YouTube stream"""
        print(f"[Cam {self.id}] Extracting URL...")
        stream_url = get_stream_url(self.source_url)
        if stream_url:
            self.cap = cv2.VideoCapture(stream_url)
            print(f"[Cam {self.id}] Connected!")
        else:
            print(f"[Cam {self.id}] Failed to connect.")

    def classify_gender(self, crop_img):
        """Runs Hugging Face ViT model on a crop"""
        try:
            # Convert BGR (OpenCV) to RGB (PIL)
            pil_img = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
            inputs = gender_processor(images=pil_img, return_tensors="pt")
            with torch.no_grad():
                outputs = gender_model(**inputs)
            prob = outputs.logits.softmax(dim=1)
            return gender_model.config.id2label[prob.argmax().item()]
        except:
            return "Unknown"

    def update(self):
        """Main Loop: Reads frame, runs AI, updates output"""
        self.connect()
        while True:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(5)
                self.connect()
                continue

            ret, frame = self.cap.read()
            if not ret:
                print(f"[Cam {self.id}] Stream lost. Reconnecting...")
                self.connect()
                continue
            
            # OPTIONAL: Resize for performance if using CPU
            # frame = cv2.resize(frame, (640, 360))

            # --- STEP 1: DETECT VIOLENCE ---
            # Using the fixed model without fusion
            try:
                violence_results = violence_model(frame, verbose=False, iou=0.5, conf=0.5)[0]
                is_violent = len(violence_results) > 0 
            except Exception as e:
                print(f"Violence Detection Error: {e}")
                is_violent = False
            
            # --- STEP 2: DETECT & TRACK PERSONS ---
            results = person_model(frame, verbose=False, classes=[0])[0] # Class 0 = Person
            detections = sv.Detections.from_ultralytics(results)
            detections = self.tracker.update_with_detections(detections)

            # --- STEP 3: ANALYZE TRACKS (GENDER) ---
            labels = []
            m_count = 0
            f_count = 0
            
            for tracker_id, bbox in zip(detections.tracker_id, detections.xyxy):
                x1, y1, x2, y2 = map(int, bbox)
                
                # Logic: Only classify gender once per ID to save speed
                if tracker_id not in self.gender_cache:
                    # Crop person
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        gender = self.classify_gender(crop)
                        self.gender_cache[tracker_id] = gender
                
                gender_label = self.gender_cache.get(tracker_id, "Checking...")
                
                # Stats Counting
                if gender_label == "Male": m_count += 1
                elif gender_label == "Female": f_count += 1
                
                labels.append(f"#{tracker_id} {gender_label}")

            # Update Stats
            self.stats = {
                "males": m_count,
                "females": f_count,
                "people_count": len(detections),
                "status": "VIOLENCE DETECTED!" if is_violent else "Safe"
            }

            # --- STEP 4: DRAW OVERLAYS ---
            annotated_frame = self.box_annotator.annotate(scene=frame.copy(), detections=detections)
            annotated_frame = self.label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
            
            # Draw Violence Warning if needed
            if is_violent:
                cv2.putText(annotated_frame, "VIOLENCE DETECTED", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            with self.lock:
                self.output_frame = annotated_frame

    def generate(self):
        """Generator function for Flask video streaming"""
        while True:
            with self.lock:
                if self.output_frame is None:
                    continue
                (flag, encodedImage) = cv2.imencode(".jpg", self.output_frame)
                if not flag:
                    continue
            yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + bytearray(encodedImage) + b'\r\n')

# --- INITIALIZE CAMERAS ---
cameras = [SmartCamera(url, i+1) for i, url in enumerate(YOUTUBE_SOURCES)]

# Start background threads for each camera
for cam in cameras:
    t = threading.Thread(target=cam.update, daemon=True)
    t.start()

# --- FLASK ROUTES ---
@app.route('/')
def index():
    # Dynamic HTML Dashboard
    cam_divs = ""
    for i in range(len(cameras)):
        cam_divs += f"""
        <div class="cam-card">
            <div class="cam-header">
                <div class="cam-title">
                    <span class="cam-icon">📹</span> CAM 0{i+1}
                </div>
                <div class="live-indicator"><span class="blink-dot"></span> LIVE</div>
            </div>
            
            <div class="video-wrapper">
                <img src="/video/{i}" class="video-feed" onerror="this.src='https://placehold.co/600x400/1e293b/FFF?text=Signal+Lost'">
                <div class="overlay-scanline"></div>
            </div>

            <div class="stats-panel" id="stats-{i}">
                <div class="skeleton-loader">Analyzing Feed...</div>
            </div>
        </div>
        """
        
    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>AI Security Command</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
        <style>
            :root {{
                --bg-color: #0f172a;
                --card-bg: #1e293b;
                --text-primary: #f8fafc;
                --text-secondary: #94a3b8;
                --accent-cyan: #06b6d4;
                --accent-green: #10b981;
                --accent-red: #ef4444;
                --border-color: #334155;
            }}

            body {{
                background-color: var(--bg-color);
                color: var(--text-primary);
                font-family: 'Inter', sans-serif;
                margin: 0;
                padding: 0;
                min-height: 100vh;
            }}

            /* Header Section */
            .navbar {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 1.5rem 2rem;
                border-bottom: 1px solid var(--border-color);
                background: rgba(15, 23, 42, 0.95);
                backdrop-filter: blur(10px);
                position: sticky;
                top: 0;
                z-index: 100;
            }}

            .brand {{
                font-size: 1.5rem;
                font-weight: 800;
                letter-spacing: -0.5px;
                display: flex;
                align-items: center;
                gap: 10px;
            }}

            .brand span {{ color: var(--accent-cyan); }}

            .system-status {{
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.85rem;
                color: var(--accent-green);
                background: rgba(16, 185, 129, 0.1);
                padding: 6px 12px;
                border-radius: 99px;
                border: 1px solid rgba(16, 185, 129, 0.2);
            }}

            /* Grid Layout */
            .grid-container {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
                gap: 24px;
                padding: 24px;
                max-width: 1600px;
                margin: 0 auto;
            }}

            /* Camera Card */
            .cam-card {{
                background: var(--card-bg);
                border: 1px solid var(--border-color);
                border-radius: 16px;
                overflow: hidden;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
                transition: transform 0.2s, box-shadow 0.2s;
            }}

            .cam-card:hover {{
                border-color: var(--accent-cyan);
                box-shadow: 0 0 15px rgba(6, 182, 212, 0.15);
                transform: translateY(-2px);
            }}

            .cam-header {{
                padding: 12px 20px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-bottom: 1px solid var(--border-color);
                background: rgba(0,0,0,0.2);
            }}

            .cam-title {{
                font-weight: 600;
                font-size: 0.9rem;
                color: var(--text-secondary);
                letter-spacing: 0.5px;
            }}

            .live-indicator {{
                font-size: 0.75rem;
                font-weight: 700;
                color: var(--accent-red);
                display: flex;
                align-items: center;
                gap: 6px;
            }}

            .blink-dot {{
                width: 8px;
                height: 8px;
                background-color: var(--accent-red);
                border-radius: 50%;
                display: inline-block;
                animation: blink-animation 1.5s infinite;
            }}

            @keyframes blink-animation {{
                0% {{ opacity: 1; box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }}
                70% {{ opacity: 0.5; box-shadow: 0 0 0 6px rgba(239, 68, 68, 0); }}
                100% {{ opacity: 1; }}
            }}

            /* Video Feed */
            .video-wrapper {{
                position: relative;
                width: 100%;
                aspect-ratio: 16/9;
                background: #000;
                overflow: hidden;
            }}

            .video-feed {{
                width: 100%;
                height: 100%;
                object-fit: cover;
                display: block;
            }}

            /* Stats Panel */
            .stats-panel {{
                padding: 16px 20px;
                background: #18212f;
                display: grid;
                grid-template-columns: 1fr auto;
                gap: 10px;
                align-items: center;
                min-height: 60px;
            }}

            /* Badges */
            .badge-group {{
                display: flex;
                gap: 8px;
            }}

            .badge {{
                display: inline-flex;
                align-items: center;
                padding: 4px 10px;
                border-radius: 6px;
                font-size: 0.8rem;
                font-weight: 600;
                font-family: 'JetBrains Mono', monospace;
            }}

            .badge-blue {{ background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.2); }}
            .badge-purple {{ background: rgba(168, 85, 247, 0.15); color: #a855f7; border: 1px solid rgba(168, 85, 247, 0.2); }}
            
            .status-safe {{ 
                background: rgba(16, 185, 129, 0.15); 
                color: var(--accent-green); 
                border: 1px solid rgba(16, 185, 129, 0.2);
                padding: 6px 16px;
                border-radius: 99px;
            }}

            .status-danger {{ 
                background: rgba(239, 68, 68, 0.2); 
                color: var(--accent-red); 
                border: 1px solid rgba(239, 68, 68, 0.4);
                padding: 6px 16px;
                border-radius: 99px;
                animation: pulse-danger 1s infinite;
                font-weight: 800;
            }}

            @keyframes pulse-danger {{
                0% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }}
                70% {{ box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }}
                100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }}
            }}
            
            /* Responsive */
            @media (max-width: 768px) {{
                .grid-container {{ grid-template-columns: 1fr; }}
            }}
        </style>
        
        <script>
            setInterval(async () => {{
                try {{
                    const response = await fetch('/api/stats');
                    const data = await response.json();
                    
                    data.forEach((cam, index) => {{
                        const el = document.getElementById('stats-' + index);
                        
                        // Define Status Badge
                        let statusBadge = cam.status === 'Safe' 
                            ? `<div class="badge status-safe">🛡️ SAFE</div>` 
                            : `<div class="badge status-danger">⚠️ VIOLENCE DETECTED</div>`;
                        
                        // Define Stats Badges
                        let statsHtml = `
                            <div class="badge-group">
                                <div class="badge badge-blue">👥 ${{cam.people_count}}</div>
                                <div class="badge badge-purple">👨 ${{cam.males}} | 👩 ${{cam.females}}</div>
                            </div>
                            <div>${{statusBadge}}</div>
                        `;
                        
                        el.innerHTML = statsHtml;
                    }});
                }} catch (e) {{ console.log("Waiting for connection..."); }}
            }}, 1000);
        </script>
    </head>
    <body>
        <nav class="navbar">
            <div class="brand">
                <span>👁️</span> SENTINEL<span>AI</span>
            </div>
            <div class="system-status">● SYSTEM ONLINE</div>
        </nav>

        <div class="grid-container">
            {cam_divs}
        </div>
    </body>
    </html>
    """
    return html

@app.route('/video/<int:id>')
def video_feed(id):
    if 0 <= id < len(cameras):
        return Response(cameras[id].generate(), mimetype='multipart/x-mixed-replace; boundary=frame')
    return "Not Found", 404

@app.route('/api/stats')
def get_stats():
    """Returns JSON data for the JavaScript frontend"""
    data = [c.stats for c in cameras]
    return jsonify(data)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)