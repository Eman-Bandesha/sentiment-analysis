#!/usr/bin/env python3
"""
Customer Satisfaction System v3.9
- Fixed: TypeError in requests (files=)
- Fixed: mat_to_response returns bytes
- Collects ALL faces in interval
- Sends average + full sentiment_list
- Exact curl -F format
- No GUI, no crashes
"""

import cv2
import numpy as np
import json
import time
import logging
import sys
import requests
from datetime import datetime, timezone
from io import BytesIO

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

__version__ = '3.9'


# ----------------------------------------------------------------------
# System Info from config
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
# Annotate Frame
# ----------------------------------------------------------------------
def annotate(frame, faces):
    for i, f in enumerate(faces):
        x1, y1, x2, y2 = f.bbox.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for p in f.kps.astype(int):
            cv2.circle(frame, tuple(p), 2, (0, 0, 255), -1)
        emo = estimate_emotion(f.kps)
        txt = f"{emo} ({f.det_score:.2f})"
        cv2.putText(frame, txt, (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


# ----------------------------------------------------------------------
# mat_to_response → returns JPEG bytes (FIXED)
# ----------------------------------------------------------------------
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
# Send Data (Exact curl -F format)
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
        'version': __version__,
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

    # FIXED: files must be list of tuples
    files = [
        ('image', ('frame.jpg', image_bytes, 'image/jpeg'))
    ]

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
        'version': __version__
    }

    log.info(f"[{sn}] Sending heartbeat to {url}")
    log.debug(f"Heartbeat payload:\n{json.dumps(data, indent=2)}")

    try:
        response = requests.post(url, data=data, headers=headers, timeout=10)
        log.info(f"[{sn}] Heartbeat response [{response.status_code}]")
        try:
            log.debug(f"Response JSON: {response.json()}")
        except:
            log.debug(f"Response text: {response.text}")
    except Exception as e:
        log.error(f"[{sn}] Heartbeat failed: {e}")


# ----------------------------------------------------------------------
# Main Detection Loop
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
        if not sn:
            log.warning("Stream missing 'sn', skipping")
            continue

        src = s.get('local_video_source') if s.get('local_video', True) else s.get('video_source')
        if not src:
            log.warning(f"Stream {sn}: no video source, skipping")
            continue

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
            'all_faces': [],       # ← Collect ALL faces in interval
            'max_frm': None,
            'max_face_count': 0,
            'last_inf': time.time(),
            'last_send': time.time(),
            'last_hb': time.time(),
            'fno': 0,
            'system': get_system_info(cfg)
        })

    if not streams:
        log.error("No valid streams")
        return

    # Initial heartbeat
    for s in streams:
        send_heartbeat(hb_url, headers, s['sn'], time_to_string(time.time()), cfg)

    try:
        while True:
            for s in streams:
                if not s['cap'].started:
                    continue
                ret, frm = s['cap'].read()
                if not ret:
                    continue

                now = time.time()
                s['fno'] += 1

                # --- Face Detection ---
                if FACE_ON and now - s['last_inf'] >= INF_INT:
                    faces = analyzer.get(frm)
                    cnt = len(faces)

                    # Console print
                    emotions = [estimate_emotion(f.kps) for f in faces]
                    print(f"[{s['sn']}] Frame {s['fno']} → Faces: {cnt}")
                    for i, e in enumerate(emotions, 1):
                        print(f"  └ Face {i}: {e}")

                    # COLLECT ALL FACES
                    for i, f in enumerate(faces, 1):
                        emo = estimate_emotion(f.kps)
                        sent = EMOTION_TO_SENTIMENT.get(emo, 0.5)
                        s['all_faces'].append({
                            'person_id': len(s['all_faces']) + 1,  # unique ID
                            'sentiment': sent,
                            'confidence': 1.0
                        })

                    # Update max frame
                    if cnt > s['max_face_count']:
                        s['max_frm'] = annotate(frm.copy(), faces)
                        s['max_face_count'] = cnt
                        log.debug(f"[{s['sn']}] Updated max frame: {cnt} faces")

                    s['last_inf'] = now

                # --- Data Send ---
                if now - s['last_send'] >= SEND_INT and s['all_faces']:
                    avg_sent = sum(f['sentiment'] for f in s['all_faces']) / len(s['all_faces'])

                    payload = {
                        'sentiment_list': s['all_faces'],
                        'average_sentiment': round(avg_sent, 4),
                        'start_time': time_to_string(s['last_send']),
                        'end_time': time_to_string(now),
                        'system': s['system']
                    }

                    frame_to_send = s['max_frm'] if s['max_frm'] is not None else frm
                    img_bytes = mat_to_response(frame_to_send, WIDTH, QUAL, now)

                    send_data(data_url, headers, payload, img_bytes, s['sn'])

                    # Reset
                    s['all_faces'] = []
                    s['max_frm'] = None
                    s['max_face_count'] = 0
                    s['last_send'] = now

                # --- Livestream ---
                if s['streamer']:
                    live_frm = s['max_frm'] if s['max_frm'] is not None else frm
                    s['streamer'].updateFrame(live_frm)

                # --- Heartbeat ---
                if now - s['last_hb'] >= HB_INT:
                    send_heartbeat(hb_url, headers, s['sn'], time_to_string(now), cfg)
                    s['last_hb'] = now

    except KeyboardInterrupt:
        log.info("Stopped by user")
    except Exception as e:
        log.error(f"Unexpected error: {e}", exc_info=True)
    finally:
        for s in streams:
            if s['cap']:
                s['cap'].stop()
            if s['streamer']:
                s['streamer'].stop_streaming()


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

    for key in ['data_send_url', 'heartbeat_url', 'X-Secret-Key']:
        if key not in cfg:
            log.error(f"Missing '{key}' in config")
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
