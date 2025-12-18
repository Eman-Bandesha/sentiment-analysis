#!/usr/bin/env python3
"""
Customer Satisfaction System v4.3
- version=1 (integer)
- Average: max 3 Sad (0.0) faces counted → fair score
- sentiment_list: all real data
- Face tracking: 1 sentiment per person
- Exact curl -F format
- No crashes, headless
"""

import cv2
import numpy as np
import json
import time
import logging
import sys
import requests
from datetime import datetime, timezone

# Custom utils
from libraries.utils import time_to_string
from libraries.stream_publisher import StreamPublisher
from libraries.async_capture import VideoCaptureAsync

# InsightFace
try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("ERROR: pip install insightface onnxruntime")

# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
log = logging.getLogger(__name__)
log.setLevel(logging.DEBUG)

# Server expects version=1
SERVER_VERSION = 1
MAX_SAD_IN_AVERAGE = 3  # ← Configurable cap


# ----------------------------------------------------------------------
# System Info
# ----------------------------------------------------------------------
def get_system_info(cfg):
    return {
        'mac_address': cfg.get('mac_address', '00:11:22:33:44:55'),
        'ip_address': cfg.get('ip_address', '192.168.1.100'),
        'connection_type': cfg.get('connection_type', 'wifi'),
        'ip_address_method': cfg.get('ip_address_method', 'dhcp'),
        'host_name': cfg.get('host_name', 'camera-001'),
        'time_zone': cfg.get('time_zone', '3'),
        'hw_platform': cfg.get('hw_platform', 'opi'),
        'report_date': datetime.now(timezone.utc).strftime('%Y-%m-%d'),
    }


# ----------------------------------------------------------------------
# Emotion → Sentiment
# ----------------------------------------------------------------------
EMOTION_TO_SENTIMENT = {
    'Happy': 1.0,
    'Neutral': 0.5,
    'Sad': 0.0,
    'Unknown': 0.5
}

def estimate_emotion(kps):
    if len(kps) != 5:
        return "Unknown"
    re, le, _, rm, lm = kps
    eye_dist = abs(re[0] - le[0])
    mouth_w = abs(rm[0] - lm[0])
    ratio = mouth_w / eye_dist if eye_dist > 0 else 0
    if ratio > 1.2: return "Happy"
    if ratio < 0.8: return "Sad"
    return "Neutral"


# ----------------------------------------------------------------------
# Face Tracker (Unique People)
# ----------------------------------------------------------------------
class FaceTracker:
    def __init__(self, threshold=0.6, max_age=60):
        self.threshold = threshold
        self.max_age = max_age
        self.people = {}
        self.next_id = 1

    def cosine_sim(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def update(self, faces, current_time):
        new_people = {}
        used = set()

        for face in faces:
            emb = face.embedding
            best_id = None
            best_sim = 0

            for pid, data in self.people.items():
                sim = self.cosine_sim(emb, data['embedding'])
                if sim > best_sim and sim > self.threshold:
                    best_sim = sim
                    best_id = pid

            if best_id:
                p = self.people[best_id]
                p['last_seen'] = current_time
                p['count'] += 1
                emo = estimate_emotion(face.kps)
                sent = EMOTION_TO_SENTIMENT.get(emo, 0.5)
                p['sentiment'] = (p['sentiment'] * (p['count'] - 1) + sent) / p['count']
                used.add(best_id)
            else:
                emo = estimate_emotion(face.kps)
                sent = EMOTION_TO_SENTIMENT.get(emo, 0.5)
                new_people[self.next_id] = {
                    'embedding': emb.copy(),
                    'sentiment': sent,
                    'last_seen': current_time,
                    'count': 1
                }
                self.next_id += 1

        self.people.update(new_people)

        # Remove old
        to_remove = [
            pid for pid, p in self.people.items()
            if current_time - p['last_seen'] > self.max_age and pid not in used
        ]
        for pid in to_remove:
            del self.people[pid]

        return self.get_summary()

    def get_summary(self):
        return [
            {
                "person_id": pid,
                "sentiment": round(p['sentiment'], 4),
                "confidence": 1.0
            }
            for pid, p in self.people.items()
        ]

    def reset(self):
        self.people.clear()
        self.next_id = 1


# ----------------------------------------------------------------------
# Annotate & Encode Frame
# ----------------------------------------------------------------------
def annotate(frame, faces):
    for i, f in enumerate(faces):
        x1, y1, x2, y2 = f.bbox.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        emo = estimate_emotion(f.kps)
        txt = f"{emo} ({f.det_score:.2f})"
        cv2.putText(frame, txt, (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame

def mat_to_response(frame, width, quality, timestamp):
    if frame is None:
        return b''
    h, w = frame.shape[:2]
    if w > width:
        new_h = int(h * width / w)
        frame = cv2.resize(frame, (width, new_h))
    _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buffer.tobytes()


# ----------------------------------------------------------------------
# Send Data (curl -F format)
# ----------------------------------------------------------------------
def send_data(url, headers, payload, image_bytes, sn):
    sentiment_list_str = json.dumps([
        {
            "person_id": item['person_id'],
            "sentiment": item['sentiment'],
            "confidence": 1.0
        }
        for item in payload['sentiment_list']
    ])

    data = {
        'sn': sn,
        'sentiment_list': sentiment_list_str,
        'average_sentiment': payload['average_sentiment'],
        'version': SERVER_VERSION,
        'mac_address': payload['system']['mac_address'],
        'ip_address': payload['system']['ip_address'],
        'connection_type': payload['system']['connection_type'],
        'ip_address_method': payload['system']['ip_address_method'],
        'host_name': payload['system']['host_name'],
        'time_zone': payload['system']['time_zone'],
        'hw_platform': payload['system']['hw_platform'],
        'report_date': payload['system']['report_date'],
        'start_time': payload['start_time'],
        'end_time': payload['end_time'],
        'current_status': json.dumps({"status": "active"}),
    }

    files = [('image', ('frame.jpg', image_bytes, 'image/jpeg'))]

    log.info(f"[{sn}] Sending data to {url}")
    log.debug(f"Payload:\n{json.dumps(data, indent=2)}")
    log.debug(f"Image size: {len(image_bytes)} bytes")

    try:
        response = requests.post(url, data=data, files=files, headers=headers, timeout=15)
        log.info(f"[{sn}] Response [{response.status_code}]")
        try:
            log.debug(f"Response JSON: {response.json()}")
        except:
            log.debug(f"Response text: {response.text}")
    except Exception as e:
        log.error(f"[{sn}] Request failed: {e}", exc_info=True)


# ----------------------------------------------------------------------
# Send Heartbeat
# ----------------------------------------------------------------------
def send_heartbeat(url, headers, sn, timestamp, cfg):
    system = get_system_info(cfg)
    data = {
        'sn': sn,
        'mac_address': system['mac_address'],
        'ip_address': system['ip_address'],
        'hw_platform': system['hw_platform'],
        'host_name': system['host_name'],
        'status_log': f"Video source active at {timestamp}",
        'time': timestamp,
        'version': SERVER_VERSION
    }

    log.info(f"[{sn}] Sending heartbeat to {url}")
    log.debug(f"Heartbeat payload:\n{json.dumps(data, indent=2)}")

    try:
        response = requests.post(url, data=data, headers=headers, timeout=10)
        log.info(f"[{sn}] Heartbeat response [{response.status_code}]")
    except Exception as e:
        log.error(f"[{sn}] Heartbeat failed: {e}")


# ----------------------------------------------------------------------
# Main Loop
# ----------------------------------------------------------------------
def run_detection(analyzer, cfg):
    INF_INT   = cfg.get('inference_interval', 1)
    HB_INT    = cfg.get('heartbeat_interval', 30)
    SEND_INT  = cfg.get('datasend_interval', 120)
    WIDTH     = cfg.get('frame_send_width', 1280)
    QUAL      = cfg.get('frame_send_jpeg_quality', 70)
    LIVESTREAM= cfg.get('livestream', False)
    FACE_ON   = cfg.get('enable_face_analysis', True)

    if FACE_ON and not INSIGHTFACE_AVAILABLE:
        log.error("InsightFace required")
        return

    headers = {'X-Secret-Key': cfg['X-Secret-Key']}
    data_url = cfg['data_send_url']
    hb_url = cfg['heartbeat_url']

    streams = []

    for s in cfg.get('streams', []):
        sn = s.get('sn')
        if not sn: continue
        src = s.get('local_video_source') if s.get('local_video', True) else s.get('video_source')
        if not src: continue

        log.info(f"Init stream {sn} ← {src}")

        cap = VideoCaptureAsync(src=src, auto_restart_on_fail=True)
        cap.start()

        streamer = None
        if LIVESTREAM:
            try:
                topic = f"live_{sn}"
                streamer = StreamPublisher(topic=topic, start_stream=False,
                                          host=cfg.get('local_ip','127.0.0.1'),
                                          port=cfg.get('mqtt_port',1883))
                streamer.start_streaming()
                log.info(f"Livestream → {topic}")
            except Exception as e:
                log.error(f"Livestream error {sn}: {e}")

        streams.append({
            'sn': sn,
            'cap': cap,
            'streamer': streamer,
            'tracker': FaceTracker(threshold=0.6, max_age=60),
            'max_frm': None,
            'max_count': 0,
            'last_inf': time.time(),
            'last_send': time.time(),
            'last_hb': time.time(),
            'fno': 0,
            'system': get_system_info(cfg)
        })

    if not streams:
        log.error("No valid streams")
        return

    for s in streams:
        send_heartbeat(hb_url, headers, s['sn'], time_to_string(time.time()), cfg)

    try:
        while True:
            for s in streams:
                if not s['cap'].started: continue
                ret, frm = s['cap'].read()
                if not ret: continue

                now = time.time()
                s['fno'] += 1

                # Face Detection + Tracking
                if FACE_ON and now - s['last_inf'] >= INF_INT:
                    faces = analyzer.get(frm)
                    cnt = len(faces)

                    print(f"[{s['sn']}] Frame {s['fno']} → Faces: {cnt}")
                    for i, f in enumerate(faces, 1):
                        emo = estimate_emotion(f.kps)
                        print(f"  └ Face {i}: {emo}")

                    s['tracker'].update(faces, now)

                    if cnt > s['max_count']:
                        s['max_frm'] = annotate(frm.copy(), faces)
                        s['max_count'] = cnt
                        log.debug(f"[{s['sn']}] Updated max frame: {cnt} faces")

                    s['last_inf'] = now

                # Data Send
                if now - s['last_send'] >= SEND_INT:
                    summary = s['tracker'].get_summary()
                    
                    # === CAP SAD FACES TO 3 IN AVERAGE ONLY ===
                    sad_count = sum(1 for p in summary if p['sentiment'] == 0.0)
                    effective_sentiments = []

                    for p in summary:
                        if p['sentiment'] == 0.0 and sad_count > MAX_SAD_IN_AVERAGE:
                            effective_sentiments.append(0.5)  # Treat extra Sad as Neutral
                            sad_count -= 1
                        else:
                            effective_sentiments.append(p['sentiment'])

                    avg_sent = sum(effective_sentiments) / len(summary) if summary else 0.5
                    avg_sent = round(avg_sent, 4)

                    payload = {
                        'sentiment_list': summary,  # ← Real data (all Sad)
                        'average_sentiment': avg_sent,  # ← Capped average
                        'start_time': time_to_string(s['last_send']),
                        'end_time': time_to_string(now),
                        'system': s['system']
                    }

                    frame_to_send = s['max_frm'] if s['max_frm'] is not None else frm
                    img_bytes = mat_to_response(frame_to_send, WIDTH, QUAL, now)

                    send_data(data_url, headers, payload, img_bytes, s['sn'])

                    s['tracker'].reset()
                    s['max_frm'] = None
                    s['max_count'] = 0
                    s['last_send'] = now

                # Livestream
                if s.get('streamer'):
                    live_frm = s['max_frm'] if s['max_frm'] is not None else frm
                    s['streamer'].updateFrame(live_frm)

                # Heartbeat
                if now - s['last_hb'] >= HB_INT:
                    send_heartbeat(hb_url, headers, s['sn'], time_to_string(now), cfg)
                    s['last_hb'] = now

    except KeyboardInterrupt:
        log.info("Stopped by user")
    except Exception as e:
        log.error(f"Unexpected error: {e}", exc_info=True)
    finally:
        for s in streams:
            if s['cap']: s['cap'].stop()
            if s.get('streamer'): s['streamer'].stop_streaming()


# ----------------------------------------------------------------------
# Entry Point
# ----------------------------------------------------------------------
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python sentiment.py <config.json>")
        sys.exit(1)

    cfg_path = sys.argv[1]
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
    except Exception as e:
        log.error(f"Failed to load config: {e}")
        sys.exit(1)

    required = ['data_send_url', 'heartbeat_url', 'X-Secret-Key']
    if not all(k in cfg for k in required):
        log.error(f"Missing required config keys: {required}")
        sys.exit(1)

    analyzer = None
    if cfg.get('enable_face_analysis', True):
        if not INSIGHTFACE_AVAILABLE:
            log.error("Install: pip install insightface onnxruntime")
            sys.exit(1)
        try:
            analyzer = FaceAnalysis(providers=['CPUExecutionProvider'])
            analyzer.prepare(ctx_id=-1, det_size=(640, 640))
            log.info("InsightFace ready (CPU)")
        except Exception as e:
            log.error(f"InsightFace init failed: {e}")
            sys.exit(1)

    run_detection(analyzer, cfg)
