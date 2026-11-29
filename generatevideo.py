"""
Dán biển báo chuyển động (từ xa lại gần) lên video nền.

Đầu ra:
- Video kết quả trong OUTPUT_VIDEO_DIR (để xem/demo).
- (Mới) Nếu SAVE_DATASET = True: cứ FRAME_SAVE_INTERVAL frame lưu 1 ảnh + nhãn YOLO
  vào OUTPUT_DATASET_DIR, dùng được để train. Bản cũ chỉ xuất video, không có nhãn.

Cách chạy:
    python generatevideo.py
    python generatevideo.py --seed 42 --no-dataset
"""

import os
import random
import argparse

import cv2
import numpy as np
from tqdm import tqdm

import synth_utils as su

# ==============================================================================
# 1. CẤU HÌNH
# ==============================================================================

INPUT_VIDEO_DIR = 'background'       # Folder chứa video gốc (.mp4, .avi, ...)
ICON_DIR_ROOT = 'sign'
CLASSES_FILE = 'classes.txt'         # Dùng chung với generatepicture.py
OUTPUT_VIDEO_DIR = 'output_videos'
VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv')

# --- Xuất dataset từ video ---
SAVE_DATASET = True
OUTPUT_DATASET_DIR = 'dataset_from_video'
FRAME_SAVE_INTERVAL = 10             # Lưu 1 frame mỗi 10 frame (frame liền nhau gần như trùng)
TRAIN_VAL_SPLIT_RATIO = 0.8          # Chia theo VIDEO để val không bị trùng cảnh với train
MIN_BOX_PX = 8
MIN_VISIBLE_RATIO = 0.5              # Biển bị cắt mép > 50% thì không gán nhãn

# --- Hiệu ứng ---
SPAWN_CHANCE = 0.1
MAX_ACTIVE_SIGNS = 3
SIGN_LIFE_DURATION = 60              # frames

# --- Priority ---
PRIORITY_CLASSES = ['bien_can_doc_theo_cot', 'bien_can_doc_theo_hang',
                    'bien_can_doc_theo_hang_khong_mui_ten']
PRIORITY_RATIO = 0.15

# --- Kích thước & biến đổi ---
START_SCALE = 0.02
END_SCALE = 0.25
OBJECT_AUG_CHANCE = 0.7
MIN_BRIGHTNESS, MAX_BRIGHTNESS = 0.7, 1.3
MIN_CONTRAST, MAX_CONTRAST = 0.7, 1.3
MAX_ROTATION_ANGLE = 5
PERSPECTIVE_MAX = 0.05
CLEAN_EDGES = True
ERODE_ITERS = 1
SEED = None

# ==============================================================================
# 2. BIỂN CHUYỂN ĐỘNG
# ==============================================================================

class MovingSign:
    def __init__(self, img, class_id, video_w, video_h, duration):
        if random.random() < OBJECT_AUG_CHANCE:
            bgr = su.adjust_color(img[:, :, :3], (MIN_BRIGHTNESS, MAX_BRIGHTNESS),
                                  (MIN_CONTRAST, MAX_CONTRAST))
            img = np.dstack([bgr, img[:, :, 3]])
            if random.random() < 0.5:
                img = su.perspective_bgra(img, PERSPECTIVE_MAX)
            if random.random() < 0.5:
                img = su.crop_to_alpha(su.rotate_bgra(
                    img, random.uniform(-MAX_ROTATION_ANGLE, MAX_ROTATION_ANGLE)))
        self.img = img
        self.class_id = class_id
        self.total_frames = duration
        self.current_frame = 0
        self.is_dead = img is None

        self.start_x = video_w // 2 + random.randint(-50, 50)
        self.start_y = video_h // 2 - random.randint(20, 100)
        side = 1 if random.random() > 0.5 else -1
        self.end_x = video_w // 2 + side * video_w * 0.45
        self.end_y = video_h + 100

    def update(self):
        self.current_frame += 1
        if self.current_frame >= self.total_frames:
            self.is_dead = True
            return None
        p = (self.current_frame / self.total_frames) ** 2
        x = int(self.start_x + (self.end_x - self.start_x) * p)
        y = int(self.start_y + (self.end_y - self.start_y) * p)
        scale = START_SCALE + (END_SCALE - START_SCALE) * p
        return x, y, scale

# ==============================================================================
# 3. MAIN
# ==============================================================================

def covered_ratio(box, others):
    """Tỉ lệ diện tích của box bị các box khác che (xấp xỉ bằng mask)."""
    if not others:
        return 0.0
    x1, y1, x2, y2 = box
    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
    for o in others:
        ox1, oy1 = max(o[0], x1) - x1, max(o[1], y1) - y1
        ox2, oy2 = min(o[2], x2) - x1, min(o[3], y2) - y1
        if ox2 > ox1 and oy2 > oy1:
            mask[oy1:oy2, ox1:ox2] = 1
    return float(mask.mean())


def parse_args():
    p = argparse.ArgumentParser(description='Dán biển báo chuyển động lên video')
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--no-dataset', action='store_true', help='Chỉ xuất video, không xuất ảnh + nhãn')
    return p.parse_args()


def main():
    args = parse_args()
    save_dataset = SAVE_DATASET and not args.no_dataset
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    class_names, class_images = su.load_classes(ICON_DIR_ROOT, CLASSES_FILE)
    priority_ids, normal_ids = su.split_priority(class_names, class_images, PRIORITY_CLASSES)
    if not class_images:
        print("❌ Không có ảnh biển báo!")
        return
    cache = su.SignCache(CLEAN_EDGES, ERODE_ITERS)

    video_files = sorted(os.path.join(INPUT_VIDEO_DIR, f) for f in os.listdir(INPUT_VIDEO_DIR)
                         if f.lower().endswith(VIDEO_EXTS))
    print(f"🎥 Tìm thấy {len(video_files)} video nền.")
    if not video_files:
        return

    os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)
    if save_dataset:
        for s in ['train', 'val', 'test']:
            os.makedirs(os.path.join(OUTPUT_DATASET_DIR, 'images', s), exist_ok=True)
            os.makedirs(os.path.join(OUTPUT_DATASET_DIR, 'labels', s), exist_ok=True)
        if len(video_files) < 2:
            print("⚠️ Chỉ có 1 video → toàn bộ frame vào train (không chia val theo video được).")

    n_saved = 0
    for vid_idx, vid_path in enumerate(video_files):
        filename = os.path.basename(vid_path)
        stem = os.path.splitext(filename)[0]
        output_path = os.path.join(OUTPUT_VIDEO_DIR, f"result_{stem}.mp4")
        split = 'train' if (len(video_files) < 2 or random.random() < TRAIN_VAL_SPLIT_RATIO) else 'val'

        cap = cv2.VideoCapture(vid_path)
        if not cap.isOpened():
            print(f"⚠️ Không mở được {filename}, bỏ qua.")
            continue
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

        active = []
        frame_idx = 0
        print(f"🎬 {filename} -> {output_path}" + (f" | dataset split: {split}" if save_dataset else ""))
        with tqdm(total=total) as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if len(active) < MAX_ACTIVE_SIGNS and random.random() < SPAWN_CHANCE:
                    cid = su.pick_class(priority_ids, normal_ids, PRIORITY_RATIO)
                    img = cache.get(random.choice(class_images[cid]))
                    if img is not None:
                        sign = MovingSign(img, cid, w, h, SIGN_LIFE_DURATION)
                        if not sign.is_dead:
                            active.append(sign)

                labels = []
                for sign in list(active):
                    state = sign.update()
                    if sign.is_dead:
                        active.remove(sign)
                        continue
                    x, y, scale = state
                    ih, iw = sign.img.shape[:2]
                    new_h = int(h * scale)
                    new_w = int(new_h * iw / ih)
                    if new_h < 2 or new_w < 2:
                        continue
                    icon = su.soften_alpha(cv2.resize(sign.img, (new_w, new_h),
                                                      interpolation=cv2.INTER_AREA))
                    full = su.alpha_bbox(icon[:, :, 3])
                    bbox = su.overlay_bgra(frame, icon, x - new_w // 2, y - new_h // 2)
                    if bbox is None or full is None:
                        continue
                    full_area = (full[2] - full[0]) * (full[3] - full[1])
                    vis_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    if (bbox[2] - bbox[0] >= MIN_BOX_PX and bbox[3] - bbox[1] >= MIN_BOX_PX
                            and vis_area >= MIN_VISIBLE_RATIO * full_area):
                        labels.append((sign.class_id, bbox))

                # Biển vẽ sau đè lên biển vẽ trước: bỏ nhãn biển bị che quá 50%
                labels = [su.to_yolo(c, b, w, h) for i, (c, b) in enumerate(labels)
                          if covered_ratio(b, [bb for _, bb in labels[i + 1:]]) <= 0.5]

                if save_dataset and labels and frame_idx % FRAME_SAVE_INTERVAL == 0:
                    name = f"vid_{vid_idx}_{stem}_{frame_idx:06d}"
                    su.imwrite_any(os.path.join(OUTPUT_DATASET_DIR, 'images', split, name + '.jpg'), frame)
                    with open(os.path.join(OUTPUT_DATASET_DIR, 'labels', split, name + '.txt'), 'w') as f:
                        f.write('\n'.join(labels) + '\n')
                    n_saved += 1

                out.write(frame)
                frame_idx += 1
                pbar.update(1)

        cap.release()
        out.release()

    if save_dataset:
        su.write_data_yaml(OUTPUT_DATASET_DIR, class_names)
        print(f"🗂️ Đã lưu {n_saved} ảnh có nhãn vào '{OUTPUT_DATASET_DIR}'.")
    print(f"🎉 XONG! Video ở '{OUTPUT_VIDEO_DIR}'.")


if __name__ == "__main__":
    main()
