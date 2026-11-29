"""
Các hàm dùng chung cho generatepicture.py và generatevideo.py.

Những điểm đã sửa so với bản cũ:
- Xoay/biến dạng ảnh: phần viền mới sinh ra luôn trong suốt (bản cũ dùng
  BORDER_TRANSPARENT nên góc ảnh chứa pixel rác).
- Xóa nền trắng: chỉ xóa vùng trắng nối liền với mép ảnh (flood fill),
  không còn đục thủng phần trắng bên trong biển.
- Ảnh biển được cắt sát theo vùng alpha, bbox tính theo pixel thật sự hiện ra.
- Đọc/ghi ảnh hỗ trợ đường dẫn có dấu tiếng Việt trên Windows.
- ID class cố định qua file classes.txt.
"""

import os
import glob
import random

import cv2
import numpy as np

IMG_EXTS = ('*.png', '*.jpg', '*.jpeg', '*.webp', '*.bmp')

# ==============================================================================
# ĐỌC / GHI ẢNH (an toàn với đường dẫn Unicode trên Windows)
# ==============================================================================

def imread_any(path, flags=cv2.IMREAD_UNCHANGED):
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_any(path, img, params=None):
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, img, params or [])
    if ok:
        buf.tofile(path)
    return ok


def list_images(folder):
    files = []
    for ext in IMG_EXTS:
        files += glob.glob(os.path.join(folder, ext))
        files += glob.glob(os.path.join(folder, ext.upper()))
    return sorted(set(files))

# ==============================================================================
# QUẢN LÝ CLASS (ID cố định)
# ==============================================================================

def load_classes(obj_root, classes_file):
    """
    Trả về (class_names, class_images).
    - class_names: list tên class, chỉ số = class_id.
    - class_images: dict class_id -> list đường dẫn ảnh.

    Lần đầu chạy: tạo classes.txt theo thứ tự alphabet (trùng ID với bản cũ).
    Các lần sau: giữ nguyên thứ tự trong classes.txt, folder mới được thêm
    vào CUỐI danh sách nên ID của các class cũ không bị lệch.
    """
    folders = sorted(d for d in os.listdir(obj_root)
                     if os.path.isdir(os.path.join(obj_root, d)))

    if os.path.exists(classes_file):
        with open(classes_file, encoding='utf-8') as f:
            names = [ln.rstrip('\n') for ln in f if ln.strip()]
        new = [d for d in folders if d not in names]
        missing = [n for n in names if n not in folders]
        if new:
            print(f"➕ Thêm {len(new)} class mới vào cuối {classes_file}: {new}")
            names += new
        if missing:
            print(f"⚠️ {len(missing)} class trong {classes_file} không còn folder "
                  f"(vẫn giữ ID để không lệch): {missing}")
    else:
        names = folders
        print(f"📝 Tạo {classes_file} với {len(names)} class.")

    with open(classes_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(names) + '\n')

    class_images = {}
    for cid, name in enumerate(names):
        imgs = list_images(os.path.join(obj_root, name)) if name in folders else []
        if imgs:
            class_images[cid] = imgs
    empty = [names[i] for i in range(len(names)) if i not in class_images and names[i] in folders]
    if empty:
        print(f"⚠️ {len(empty)} folder không có ảnh: {empty}")
    return names, class_images


def split_priority(class_names, class_images, priority_classes):
    pri = [cid for cid in class_images if class_names[cid] in priority_classes]
    nor = [cid for cid in class_images if class_names[cid] not in priority_classes]
    unknown = set(priority_classes) - set(class_names)
    if unknown:
        print(f"⚠️ PRIORITY_CLASSES không tồn tại: {sorted(unknown)}")
    return pri, nor


def pick_class(priority_ids, normal_ids, priority_ratio):
    """Chọn CLASS trước (cân bằng giữa các class), rồi mới chọn ảnh trong class."""
    if priority_ids and (random.random() < priority_ratio or not normal_ids):
        return random.choice(priority_ids)
    return random.choice(normal_ids)

# ==============================================================================
# CHUẨN BỊ ẢNH BIỂN BÁO
# ==============================================================================

def to_bgra(image, white_thresh=225):
    """
    Đưa ảnh về BGRA.
    - Ảnh đã có alpha: giữ nguyên.
    - Ảnh không có alpha: chỉ xóa vùng gần trắng NỐI LIỀN VỚI MÉP ẢNH
      (nền trắng xung quanh). Phần trắng bên trong biển được giữ nguyên.
      Ảnh biển chữ nhật tràn viền (mép không trắng) giữ nguyên toàn bộ.
    """
    if image is None:
        return None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return image
    if image.shape[2] != 3:
        return None

    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    white = (image.min(axis=2) >= white_thresh).astype(np.uint8)

    n, labels = cv2.connectedComponents(white, connectivity=4)
    if n > 1:
        border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        bg_labels = np.unique(border[border > 0])
        bg_mask = np.isin(labels, bg_labels)
        bgra[:, :, 3][bg_mask] = 0
    return bgra


def clean_edges(img, erode_iters=1):
    """Nhị phân hóa alpha và gọt viền để bỏ quầng trắng/đen sau khi tách nền."""
    a = img[:, :, 3]
    _, a = cv2.threshold(a, 200, 255, cv2.THRESH_BINARY)
    if erode_iters > 0:
        a = cv2.erode(a, np.ones((3, 3), np.uint8), iterations=erode_iters)
    out = img.copy()
    out[:, :, 3] = a
    return out


def alpha_bbox(alpha, thresh=64):
    """bbox (x1, y1, x2, y2) của vùng alpha > thresh, x2/y2 là exclusive. None nếu rỗng."""
    ys, xs = np.where(alpha > thresh)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_to_alpha(img):
    bb = alpha_bbox(img[:, :, 3])
    if bb is None:
        return None
    x1, y1, x2, y2 = bb
    return img[y1:y2, x1:x2].copy()


class SignCache:
    """Đọc + chuẩn hóa mỗi ảnh biển MỘT lần, các lần sau lấy từ RAM."""

    def __init__(self, clean=True, erode_iters=1, max_side=400):
        self.clean = clean
        self.erode_iters = erode_iters
        self.max_side = max_side
        self._cache = {}

    def get(self, path):
        if path not in self._cache:
            img = to_bgra(imread_any(path))
            if img is not None:
                if self.clean:
                    img = clean_edges(img, self.erode_iters)
                img = crop_to_alpha(img)
            if img is not None and max(img.shape[:2]) > self.max_side:
                s = self.max_side / max(img.shape[:2])
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if img is None:
                print(f"⚠️ Bỏ qua ảnh lỗi/rỗng: {path}")
            self._cache[path] = img
        img = self._cache[path]
        return None if img is None else img.copy()

# ==============================================================================
# AUGMENTATION
# ==============================================================================

def rotate_bgra(img, angle):
    """Xoay, mở rộng khung, phần viền mới là trong suốt."""
    h, w = img.shape[:2]
    c = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(c, angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(np.ceil(h * sin + w * cos)), int(np.ceil(h * cos + w * sin))
    M[0, 2] += nW / 2 - c[0]
    M[1, 2] += nH / 2 - c[1]
    return cv2.warpAffine(img, M, (nW, nH), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def perspective_bgra(img, max_ratio):
    """Biến dạng phối cảnh nhẹ (giả lập biển nhìn nghiêng)."""
    if max_ratio <= 0:
        return img
    h, w = img.shape[:2]
    pad = int(np.ceil(max(h, w) * max_ratio))
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = np.random.uniform(-max_ratio, max_ratio, (4, 2)) * [w, h]
    dst = (src + jitter + pad).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (w + 2 * pad, h + 2 * pad), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return crop_to_alpha(out) if alpha_bbox(out[:, :, 3]) else img


def adjust_color(bgr, brightness_range, contrast_range):
    """Sáng/tối (nhân) + tương phản quanh giá trị trung bình."""
    out = bgr.astype(np.float32)
    if random.random() < 0.5:
        out *= random.uniform(*brightness_range)
    if random.random() < 0.5:
        c = random.uniform(*contrast_range)
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = (out - mean) * c + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def motion_blur(bgr, k):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1.0)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(bgr, -1, kernel)


def blur_small(img, max_kernel, motion_chance=0.3):
    """Làm mờ SAU khi resize (bản cũ làm mờ trước resize nên gần như vô tác dụng)."""
    bgr, a = img[:, :, :3], img[:, :, 3]
    if random.random() < motion_chance:
        bgr = motion_blur(bgr, random.choice(range(3, max(3, max_kernel) + 1, 2)))
    else:
        k = random.choice(range(3, max(3, max_kernel) + 1, 2))
        bgr = cv2.GaussianBlur(bgr, (k, k), 0)
    return np.dstack([bgr, a])


def soften_alpha(img):
    """Làm mềm viền alpha 1px để biển hòa vào nền tự nhiên hơn (khử răng cưa)."""
    out = img.copy()
    out[:, :, 3] = cv2.GaussianBlur(img[:, :, 3], (3, 3), 0)
    return out


def match_brightness(obj_bgr, bg_roi, strength):
    """Kéo độ sáng của biển về gần độ sáng vùng nền (giảm cảm giác 'dán')."""
    if strength <= 0 or bg_roi.size == 0:
        return obj_bgr
    ratio = (bg_roi.mean() + 1) / (obj_bgr.mean() + 1)
    ratio = float(np.clip(ratio ** strength, 0.6, 1.4))
    return np.clip(obj_bgr.astype(np.float32) * ratio, 0, 255).astype(np.uint8)

# ==============================================================================
# DÁN ẢNH
# ==============================================================================

def overlay_bgra(background, overlay, x, y):
    """
    Dán overlay (BGRA) lên background tại (x, y), tự cắt phần tràn ra ngoài.
    Trả về bbox (x1, y1, x2, y2) của phần biển THỰC SỰ hiện ra (theo alpha),
    hoặc None nếu không có pixel nào hiện ra.
    """
    bh, bw = background.shape[:2]
    oh, ow = overlay.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(bw, x + ow), min(bh, y + oh)
    if x2 <= x1 or y2 <= y1:
        return None

    crop = overlay[y1 - y:y2 - y, x1 - x:x2 - x]
    a = crop[:, :, 3:4].astype(np.float32) / 255.0
    roi = background[y1:y2, x1:x2].astype(np.float32)
    background[y1:y2, x1:x2] = (roi * (1 - a) + crop[:, :, :3].astype(np.float32) * a).astype(np.uint8)

    bb = alpha_bbox(crop[:, :, 3])
    if bb is None:
        return None
    return x1 + bb[0], y1 + bb[1], x1 + bb[2], y1 + bb[3]


def overlap_ratio(a, b):
    """Diện tích giao / diện tích box nhỏ hơn (đo mức che khuất)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(area, 1)


def to_yolo(class_id, bbox, img_w, img_h):
    x1, y1, x2, y2 = bbox
    return (f"{class_id} {(x1 + x2) / 2 / img_w:.6f} {(y1 + y2) / 2 / img_h:.6f} "
            f"{(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}")


def write_data_yaml(out_dir, class_names):
    import yaml
    data = {
        'path': os.path.abspath(out_dir),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': len(class_names),
        'names': {i: n for i, n in enumerate(class_names)},
    }
    with open(os.path.join(out_dir, 'data.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(data, f, sort_keys=False, allow_unicode=True)
