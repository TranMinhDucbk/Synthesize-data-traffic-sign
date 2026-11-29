"""
Sinh ảnh tổng hợp + nhãn YOLO bằng cách dán biển báo (folder `sign/`) lên ảnh nền
(folder `background/`).

Cách chạy:
    python generatepicture.py                      # hiện menu chọn chế độ như cũ
    python generatepicture.py --mode trainval      # sinh train + val
    python generatepicture.py --mode test          # sinh test (10% số ảnh)
    python generatepicture.py --mode trainval --num 2000 --seed 42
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

# --- Đường dẫn ---
BG_DIR = 'background'
OBJ_DIR_ROOT = 'sign'
CLASSES_FILE = 'classes.txt'        # Cố định ID class. ĐỪNG xóa sau khi đã train.
BASE_OUTPUT_DIR = 'dataset_final_clean_priority'

# --- Class ưu tiên ---
PRIORITY_CLASSES = ['bien_can_doc_theo_cot', 'bien_can_doc_theo_hang', 'bien_can_doc_1_o',
                    'bien_can_doc_theo_hang_khong_mui_ten', 'bien_1_mui_ten_1_o']
PRIORITY_RATIO = 0.15               # 15% số biển được dán thuộc nhóm ưu tiên

# --- Thông số sinh ảnh ---
NUM_IMAGES_TO_GENERATE = 10000
TEST_RATIO = 0.1                    # Chế độ test sinh 10% số ảnh
TRAIN_VAL_SPLIT_RATIO = 0.8         # 80% train, 20% val
MIN_OBJECTS_PER_IMAGE = 2
MAX_OBJECTS_PER_IMAGE = 5
MIN_SCALE = 0.05                    # Chiều cao biển = 5%..20% chiều cao ảnh nền
MAX_SCALE = 0.2
MAX_OVERLAP = 0.1                   # Không cho 2 biển che nhau quá 10%
PLACEMENT_TRIES = 15                # Số lần thử tìm vị trí không chồng lấn
MIN_BOX_PX = 8                      # Bỏ biển nhỏ hơn 8px (không học được)
SEED = None                         # Đặt số nguyên (vd 42) để tái lập kết quả

# --- Augmentation ---
OBJECT_AUG_CHANCE = 0.7
MIN_BRIGHTNESS, MAX_BRIGHTNESS = 0.7, 1.3
MIN_CONTRAST, MAX_CONTRAST = 0.5, 1.5    # <1: nhờ nhờ, sương mù; >1: gắt
MAX_ROTATION_ANGLE = 15
PERSPECTIVE_CHANCE = 0.5
PERSPECTIVE_MAX = 0.08              # Độ méo phối cảnh tối đa (8% kích thước)
BLUR_CHANCE = 0.4
MAX_BLUR_KERNEL = 5                 # Áp dụng SAU khi resize
MATCH_BRIGHTNESS = 0.3              # 0 = tắt; kéo độ sáng biển theo nền

# --- Augmentation toàn ảnh ---
NOISE_CHANCE = 0.3
NOISE_STD_MAX = 8
JPEG_QUALITY_RANGE = (60, 95)       # Giả lập nén ảnh camera

# --- Làm sạch viền ---
CLEAN_EDGES = True
ERODE_ITERS = 1

# ==============================================================================
# 2. SINH MỘT ẢNH
# ==============================================================================

def prepare_object(obj, target_h):
    """Augment hình học + màu, resize về chiều cao target_h. Trả về BGRA hoặc None."""
    do_aug = random.random() < OBJECT_AUG_CHANCE

    if do_aug:
        bgr = su.adjust_color(obj[:, :, :3], (MIN_BRIGHTNESS, MAX_BRIGHTNESS),
                              (MIN_CONTRAST, MAX_CONTRAST))
        obj = np.dstack([bgr, obj[:, :, 3]])
        if random.random() < PERSPECTIVE_CHANCE:
            obj = su.perspective_bgra(obj, PERSPECTIVE_MAX)
        if random.random() < 0.5:
            obj = su.rotate_bgra(obj, random.uniform(-MAX_ROTATION_ANGLE, MAX_ROTATION_ANGLE))
            obj = su.crop_to_alpha(obj)
            if obj is None:
                return None

    h, w = obj.shape[:2]
    new_h = max(1, int(target_h))
    new_w = max(1, int(round(new_h * w / h)))
    interp = cv2.INTER_AREA if new_h < h else cv2.INTER_LINEAR
    obj = cv2.resize(obj, (new_w, new_h), interpolation=interp)

    if do_aug and random.random() < BLUR_CHANCE and min(new_h, new_w) >= 12:
        obj = su.blur_small(obj, MAX_BLUR_KERNEL)
    return su.soften_alpha(obj)


def find_position(bg_w, bg_h, obj, placed):
    oh, ow = obj.shape[:2]
    if ow >= bg_w or oh >= bg_h:
        return None
    for _ in range(PLACEMENT_TRIES):
        x = random.randint(0, bg_w - ow)
        y = random.randint(0, bg_h - oh)
        box = (x, y, x + ow, y + oh)
        if all(su.overlap_ratio(box, p) <= MAX_OVERLAP for p in placed):
            return x, y
    return None


def generate_one(bg_img, sign_cache, class_images, priority_ids, normal_ids):
    bg_h, bg_w = bg_img.shape[:2]
    labels, placed = [], []

    for _ in range(random.randint(MIN_OBJECTS_PER_IMAGE, MAX_OBJECTS_PER_IMAGE)):
        cid = su.pick_class(priority_ids, normal_ids, PRIORITY_RATIO)
        obj = sign_cache.get(random.choice(class_images[cid]))
        if obj is None:
            continue

        obj = prepare_object(obj, bg_h * random.uniform(MIN_SCALE, MAX_SCALE))
        if obj is None:
            continue

        pos = find_position(bg_w, bg_h, obj, placed)
        if pos is None:
            continue
        x, y = pos

        if MATCH_BRIGHTNESS > 0:
            roi = bg_img[y:y + obj.shape[0], x:x + obj.shape[1]]
            obj[:, :, :3] = su.match_brightness(obj[:, :, :3], roi, MATCH_BRIGHTNESS)

        bbox = su.overlay_bgra(bg_img, obj, x, y)
        if bbox is None:
            continue
        if bbox[2] - bbox[0] < MIN_BOX_PX or bbox[3] - bbox[1] < MIN_BOX_PX:
            continue
        placed.append(bbox)
        labels.append(su.to_yolo(cid, bbox, bg_w, bg_h))

    if labels and random.random() < NOISE_CHANCE:
        noise = np.random.normal(0, random.uniform(2, NOISE_STD_MAX), bg_img.shape)
        bg_img = np.clip(bg_img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return bg_img, labels

# ==============================================================================
# 3. MAIN
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='Sinh dữ liệu biển báo tổng hợp cho YOLO')
    p.add_argument('--mode', choices=['trainval', 'test'], help='Bỏ trống để hiện menu')
    p.add_argument('--num', type=int, default=NUM_IMAGES_TO_GENERATE)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--out', default=BASE_OUTPUT_DIR)
    return p.parse_args()


def ask_mode(num):
    print("=" * 50)
    print("🚦 CHỌN CHẾ ĐỘ SINH DỮ LIỆU:")
    print(f"   1. Sinh tập Train & Val ({num} ảnh)")
    print(f"   2. Sinh tập Test ({max(1, int(num * TEST_RATIO))} ảnh)")
    print("=" * 50)
    return 'test' if input("👉 Nhập lựa chọn (1 hoặc 2): ").strip() == '2' else 'trainval'


def main():
    args = parse_args()
    mode = args.mode or ask_mode(args.num)
    is_test = mode == 'test'
    n_images = max(1, int(args.num * TEST_RATIO)) if is_test else args.num

    if args.seed is not None:
        seed = args.seed + (1 if is_test else 0)   # test khác train dù cùng seed
        random.seed(seed)
        np.random.seed(seed)

    if not os.path.isdir(OBJ_DIR_ROOT):
        print(f"❌ Không tìm thấy thư mục biển báo: {OBJ_DIR_ROOT}")
        return
    class_names, class_images = su.load_classes(OBJ_DIR_ROOT, CLASSES_FILE)
    priority_ids, normal_ids = su.split_priority(class_names, class_images, PRIORITY_CLASSES)
    if not class_images:
        print("❌ Không có ảnh biển báo nào.")
        return
    print(f"✅ {len(class_names)} class | có ảnh: {len(class_images)} | "
          f"ưu tiên: {len(priority_ids)} | thường: {len(normal_ids)}")

    backgrounds = su.list_images(BG_DIR)
    if not backgrounds:
        print(f"❌ Không tìm thấy ảnh nền trong {BG_DIR}")
        return

    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(args.out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'labels', split), exist_ok=True)

    sign_cache = su.SignCache(CLEAN_EDGES, ERODE_ITERS)
    prefix = 'test' if is_test else 'train'
    stats = {'train': 0, 'val': 0, 'test': 0, 'skipped': 0, 'objects': 0}

    print(f"🚀 Sinh {n_images} ảnh ({mode})...")
    for i in tqdm(range(n_images)):
        bg_img = su.imread_any(random.choice(backgrounds), cv2.IMREAD_COLOR)
        if bg_img is None:
            stats['skipped'] += 1
            continue

        img, labels = generate_one(bg_img, sign_cache, class_images, priority_ids, normal_ids)
        if not labels:
            stats['skipped'] += 1
            continue

        split = 'test' if is_test else ('train' if random.random() < TRAIN_VAL_SPLIT_RATIO else 'val')
        name = f"gen_{prefix}_{i}"
        q = random.randint(*JPEG_QUALITY_RANGE)
        su.imwrite_any(os.path.join(args.out, 'images', split, name + '.jpg'), img,
                       [cv2.IMWRITE_JPEG_QUALITY, q])
        with open(os.path.join(args.out, 'labels', split, name + '.txt'), 'w') as f:
            f.write('\n'.join(labels) + '\n')
        stats[split] += 1
        stats['objects'] += len(labels)

    su.write_data_yaml(args.out, class_names)
    print(f"\n📊 train={stats['train']} val={stats['val']} test={stats['test']} | "
          f"bỏ qua={stats['skipped']} | tổng số biển={stats['objects']}")
    print(f"🎉 HOÀN TẤT! Dữ liệu ở: {os.path.abspath(args.out)}")
    print("⚠️ Lưu ý: train/val/test dùng chung ảnh nền và ảnh biển, nên đánh giá "
          "cuối cùng trên ảnh THẬT.")


if __name__ == "__main__":
    main()
