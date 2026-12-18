"""
convert_presets_h264.py
=======================
Converts all preset live tracking videos to web-standard H.264 MP4 and copies
telemetry JSONs to static/outputs so the web UI has instant, playable previews.
"""
import os
import shutil
import subprocess
import glob

OUTPUT_DIR = "output_videos"
STATIC_OUTPUT_DIR = "static/outputs"
os.makedirs(STATIC_OUTPUT_DIR, exist_ok=True)

live_videos = glob.glob(os.path.join(OUTPUT_DIR, "*_live.mp4"))
print(f"Found {len(live_videos)} live tracking videos to convert to H.264...")

for v in live_videos:
    base = os.path.basename(v)
    target_mp4 = os.path.join(STATIC_OUTPUT_DIR, base)
    
    # Also create common aliases e.g. sn_live.mp4, Video_Project_live.mp4, etc.
    cmd = [
        "ffmpeg", "-y",
        "-i", v,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        target_mp4
    ]
    print(f"Encoding {base} -> {target_mp4}...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error encoding {base}: {res.stderr[:200]}")
    else:
        print(f"  [OK] {target_mp4} ({os.path.getsize(target_mp4)/(1024*1024):.2f} MB)")

    # Also copy corresponding detections JSON if available
    json_base = base.replace(".mp4", "_detections.json")
    src_json = os.path.join(OUTPUT_DIR, json_base)
    if os.path.isfile(src_json):
        dst_json = os.path.join(STATIC_OUTPUT_DIR, json_base)
        shutil.copy2(src_json, dst_json)
        print(f"  [OK] Copied {dst_json}")

print("All preset videos converted to web-compliant H.264!")
