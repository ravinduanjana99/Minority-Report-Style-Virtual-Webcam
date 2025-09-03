import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass, field
from typing import Tuple, List, Optional

# ========= Configuration =========
IMAGE_PATHS = [
    "img1.png",
    "img2.jpg",    
]

WINDOW_NAME = "Minority Report Board"
CAM_INDEX = 0                     
MAX_WIDTH, MAX_HEIGHT = 1280, 720 # target capture resolution
PINCH_RATIO = 0.06                
SMOOTHING = 0.35                  
MIN_SCALE, MAX_SCALE = 0.2, 3.5


def ensure_rgba(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise FileNotFoundError("One of the images failed to load. Check IMAGE_PATHS.")
    if img.shape[2] == 3:
        # add opaque alpha channel
        alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha], axis=2)
    return img

def alpha_blit(dst: np.ndarray, src_rgba: np.ndarray, top_left: Tuple[int,int]) -> None:
    """Alpha blend src_rgba onto dst at top_left (x,y). Clips automatically."""
    x, y = top_left
    h, w = src_rgba.shape[:2]
    H, W = dst.shape[:2]

    # clip
    if x >= W or y >= H or x + w <= 0 or y + h <= 0:
        return
    x0 = max(x, 0)
    y0 = max(y, 0)
    x1 = min(x + w, W)
    y1 = min(y + h, H)

    sx0 = x0 - x
    sy0 = y0 - y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    roi = dst[y0:y1, x0:x1]
    src = src_rgba[sy0:sy1, sx0:sx1]
    src_rgb = src[..., :3].astype(np.float32)
    alpha = (src[..., 3:4].astype(np.float32)) / 255.0

    # blend
    roi[:] = (alpha * src_rgb + (1.0 - alpha) * roi.astype(np.float32)).astype(np.uint8)

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def lerp2(pa: Tuple[float,float], pb: Tuple[float,float], t: float) -> Tuple[float,float]:
    return (lerp(pa[0], pb[0], t), lerp(pa[1], pb[1], t))

# ========= Image object =========

@dataclass
class BoardImage:
    original: np.ndarray             # RGBA
    center: Tuple[float, float]      # (x, y) center in screen space
    scale: float = 0.5
    z: int = 0                       # draw order (higher = on top)
    vel: Tuple[float, float] = (0.0, 0.0)

    # drag/resize state
    is_grabbed_single: bool = False
    is_grabbed_both: bool = False
    grab_offset: Tuple[float, float] = (0.0, 0.0)
    initial_twohand_dist: float = 0.0
    initial_scale: float = 1.0

    def size(self) -> Tuple[int, int]:
        h, w = self.original.shape[:2]
        return int(w * self.scale), int(h * self.scale)

    def bbox(self) -> Tuple[int, int, int, int]:
        w, h = self.size()
        x = int(self.center[0] - w / 2)
        y = int(self.center[1] - h / 2)
        return x, y, w, h

    def hit_test(self, px: float, py: float) -> bool:
        x, y, w, h = self.bbox()
        return (x <= px <= x + w) and (y <= py <= y + h)

    def draw(self, frame: np.ndarray) -> None:
        w, h = self.size()
        if w <= 1 or h <= 1:
            return
        resized = cv2.resize(self.original, (w, h), interpolation=cv2.INTER_AREA)
        x, y, _, _ = self.bbox()
        alpha_blit(frame, resized, (x, y))

# ========= Hand tracking =========

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

class HandTracker:
    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1
        )

    def process(self, frame_bgr: np.ndarray):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return self.hands.process(rgb)

# ========= Main app =========

class MinorityReportApp:
    def __init__(self, image_paths: List[str], frame_size: Tuple[int,int]):
        W, H = frame_size
        imgs = [ensure_rgba(cv2.imread(p, cv2.IMREAD_UNCHANGED)) for p in image_paths]
        cx = [W * 0.25, W * 0.75, W * 0.25, W * 0.75]
        cy = [H * 0.3,  H * 0.3,  H * 0.7,  H * 0.7]
        self.images: List[BoardImage] = [
            BoardImage(imgs[i], (cx[i], cy[i]), scale=0.5 + 0.1*i, z=i) for i in range(len(imgs))
        ]
        self.tracker = HandTracker()
        self.frame_size = frame_size
        self.frame_diag = (W**2 + H**2) ** 0.5
        self.pinch_thresh_px = PINCH_RATIO * self.frame_diag

        # runtime state
        self.active_idx: Optional[int] = None
        self.twohand_active: bool = False

    def bring_to_front(self, idx: int):
        maxz = max(img.z for img in self.images) + 1
        self.images[idx].z = maxz
        # sort by z so later draw overlays earlier ones
        self.images.sort(key=lambda im: im.z)

    def get_index_and_thumb_px(self, hand_landmarks, W, H):
        lm = hand_landmarks.landmark
        idx = lm[8]  # index tip
        thb = lm[4]  # thumb tip
        ix, iy = int(idx.x * W), int(idx.y * H)
        tx, ty = int(thb.x * W), int(thb.y * H)
        return (ix, iy), (tx, ty)

    def step(self, frame: np.ndarray) -> np.ndarray:
        H, W = frame.shape[0], frame.shape[1]
        result = self.tracker.process(frame)
        pinch_points = []   # list of dicts per hand: {index:(x,y), thumb:(x,y), dist:float}

        if result.multi_hand_landmarks:
            for handLm in result.multi_hand_landmarks:
                (ix, iy), (tx, ty) = self.get_index_and_thumb_px(handLm, W, H)
                dist = ((ix - tx)**2 + (iy - ty)**2) ** 0.5
                pinch_points.append({"index": (ix, iy), "thumb": (tx, ty), "dist": dist})

                # optional: draw bones
                mp_drawing.draw_landmarks(
                    frame, handLm, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

        # --- Interaction logic ---
        num_pinches = sum(1 for p in pinch_points if p["dist"] < self.pinch_thresh_px)

        # decide grabs
        if num_pinches == 1:
            # Single-hand pinch: move
            hand = next(p for p in pinch_points if p["dist"] < self.pinch_thresh_px)
            cursor = hand["index"]

            if self.active_idx is None:
                # Try to pick topmost image under cursor
                hit_idx = self.pick_topmost(cursor)
                if hit_idx is not None:
                    self.active_idx = hit_idx
                    self.bring_to_front(hit_idx)
                    img = self.images[hit_idx]
                    cx, cy = img.center
                    ox, oy = cursor[0] - cx, cursor[1] - cy
                    img.grab_offset = (ox, oy)
                    img.is_grabbed_single = True
                    img.is_grabbed_both = False
            else:
                # Continue moving the active image
                img = self.images[self.active_idx]
                target_center = (cursor[0] - img.grab_offset[0], cursor[1] - img.grab_offset[1])
                img.center = lerp2(img.center, target_center, 1.0 - SMOOTHING)

        elif num_pinches >= 2:
            # Two-hand pinch: scale (and move to midpoint)
            # pick two closest pinch hands
            hands = [p for p in pinch_points if p["dist"] < self.pinch_thresh_px]
            if len(hands) >= 2:
                h1, h2 = hands[0], hands[1]
                p1, p2 = h1["index"], h2["index"]
                curr_dist = ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) ** 0.5
                mid = ((p1[0]+p2[0])/2.0, (p1[1]+p2[1])/2.0)

                if self.active_idx is None:
                    # attempt to activate image under midpoint
                    hit_idx = self.pick_topmost((int(mid[0]), int(mid[1])))
                    if hit_idx is not None:
                        self.active_idx = hit_idx
                        self.bring_to_front(hit_idx)
                        img = self.images[hit_idx]
                        img.is_grabbed_both = True
                        img.is_grabbed_single = False
                        img.initial_twohand_dist = curr_dist
                        img.initial_scale = img.scale
                else:
                    img = self.images[self.active_idx]
                    if not img.is_grabbed_both:
                        img.is_grabbed_both = True
                        img.is_grabbed_single = False
                        img.initial_twohand_dist = curr_dist
                        img.initial_scale = img.scale

                    # scale relative to initial two-hand distance
                    if img.initial_twohand_dist > 1e-3:
                        scale_factor = curr_dist / img.initial_twohand_dist
                        new_scale = np.clip(img.initial_scale * scale_factor, MIN_SCALE, MAX_SCALE)
                        img.scale = float(lerp(img.scale, new_scale, 1.0 - SMOOTHING))
                    # move toward midpoint
                    img.center = lerp2(img.center, mid, 1.0 - SMOOTHING)

        else:
            # No pinch: release any grabs
            if self.active_idx is not None:
                img = self.images[self.active_idx]
                img.is_grabbed_single = False
                img.is_grabbed_both = False
                # Keep active_idx so next pinch continues on same image only if cursor is still on it
                # Otherwise, clear it to require re-pick
                # We choose to clear it to avoid accidental future scaling
                self.active_idx = None

        # --- Draw images (sorted by z) ---
        for img in sorted(self.images, key=lambda im: im.z):
            img.draw(frame)

        # draw small cursors for detected hands
        for p in pinch_points:
            cv2.circle(frame, p["index"], 8, (255, 255, 255), -1)
            cv2.circle(frame, p["thumb"], 6, (0, 0, 0), -1)
            # visual pinch line
            cv2.line(frame, p["index"], p["thumb"], (200, 200, 200), 1)

        return frame

    def pick_topmost(self, cursor: Tuple[int,int]) -> Optional[int]:
        x, y = cursor
        # search by descending z
        for idx in sorted(range(len(self.images)), key=lambda i: self.images[i].z, reverse=True):
            if self.images[idx].hit_test(x, y):
                return idx
        return None

    def reset(self):
        W, H = self.frame_size
        cx = [W * 0.25, W * 0.75, W * 0.25, W * 0.75]
        cy = [H * 0.3,  H * 0.3,  H * 0.7,  H * 0.7]
        for i, img in enumerate(self.images):
            img.center = (cx[i % 4], cy[i % 4])
            img.scale = 0.5 + 0.1 * (i % 4)
            img.is_grabbed_both = img.is_grabbed_single = False
        self.active_idx = None

def main():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, MAX_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, MAX_HEIGHT)

    ok, frame = cap.read()
    if not ok:
        print("Cannot access webcam. Check CAM_INDEX or permissions.")
        return

    H, W = frame.shape[0], frame.shape[1]
    app = MinorityReportApp(IMAGE_PATHS, (W, H))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, W, H)

    print("\nControls: pinch to grab/move, two-hand pinch to resize, R=reset, Q=quit\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # mirror for natural interaction
        out = app.step(frame)

        cv2.putText(out, "Pinch: move | Two-hand pinch: resize | R reset | Q quit",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(out, "Pinch: move | Two-hand pinch: resize | R reset | Q quit",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key in (ord('r'), ord('R')):
            app.reset()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
