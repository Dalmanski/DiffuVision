import gc
import json
import os
import queue
import sys
import threading
import traceback
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import cv2
import customtkinter as ctk
import numpy as np
import torch
from tkinter import filedialog, messagebox
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline, StableDiffusionInpaintPipeline, UniPCMultistepScheduler
from insightface.app import FaceAnalysis
from controlnet_aux import OpenposeDetector
from controlnet_aux.open_pose.body import Keypoint
from controlnet_aux.open_pose.util import draw_bodypose, draw_facepose, draw_handpose
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

from WIP.pose_editor import SkeletonEditor, JOINT_NAMES, BONES, PARENT_MAP
from modules.sd_ideal import SDIdealImageMixin
from utils.image_loader import flatten_alpha
from utils import chain_bridge


CHECKPOINT_PATH = r"Z:\Models\lazymixRealAmateur_v40Inpainting_fp16.safetensors"
CONTROLNET_MODEL = "lllyasviel/control_v11p_sd15_openpose"
OPENPOSE_MODEL = "lllyasviel/ControlNet"
SEGFORMER_MODEL = "mattmdjaga/segformer_b2_clothes"
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_BODY = "ip-adapter-plus_sd15.safetensors"
IP_ADAPTER_FACE = "ip-adapter-plus-face_sd15.safetensors"
LAMA_PATH = os.path.join(os.path.expanduser("~"), ".cache", "lama", "big-lama.pt")
ESRGAN_PATH = os.path.join(os.path.expanduser("~"), ".cache", "realesrgan", "RealESRGAN_x4plus.pth")

CONFIG_DIR = os.path.join(BASE_DIR, "config", "openpose")
DEFAULT_CONFIG_PATH = os.path.join(CONFIG_DIR, "default.json")

DEVICE = "cuda"
LANCZOS = Image.Resampling.LANCZOS
MODEL_MAX_SIDE = 768
PIXEL_BUDGET = 512 * 768
FULL_MAX_SIDE = 2048
ESRGAN_MIX = 0.6
DETAIL_TILE = 512
DETAIL_OVERLAP = 128
FACE_SIZE = 512
SEP = "=" * 40

TORSO_JOINTS = ("RShoulder", "LShoulder", "LHip", "RHip")
HEAD_JOINTS = ("Nose", "REye", "LEye", "REar", "LEar")
END_JOINTS = ("RWrist", "LWrist", "RAnkle", "LAnkle")

STRING_KEYS = ("checkpoint_path", "positive_prompt", "negative_prompt")
INT_KEYS = ("body_steps", "face_refinement_steps", "seed")
ABOVE_ZERO_KEYS = ("body_guidance_scale", "face_refinement_cfg", "face_crop_scale")
STRENGTH_KEYS = ("identity_strength", "face_identity_strength", "openpose_strength", "face_refinement_strength", "face_refinement_ip_scale", "detail_strength", "hand_refinement_strength", "foot_refinement_strength")
MASK_KEYS = ("body_mask_expand", "mask_feather", "moved_joint_threshold", "face_mask_expand_x", "face_mask_expand_y", "face_mask_feather")
NUMBER_KEYS = INT_KEYS + ABOVE_ZERO_KEYS + STRENGTH_KEYS + MASK_KEYS

FACE_PROMPT = "high quality realistic human face, same person, same facial identity, same facial features, same eyes, same nose, same mouth, same face shape, realistic skin, natural expression, photorealistic, sharp detailed face, preserve face position and proportions"
FACE_NEGATIVE = "different person, different identity, different face, changed facial structure, shifted face, warped face, misaligned face, deformed face, distorted face, asymmetric face, bad eyes, malformed eyes, extra eyes, crossed eyes, malformed nose, malformed mouth, blurry face, low detail face, plastic skin, cartoon, anime, mutation, low quality"
PART_SIZE = 512
PART_PROMPTS = {
    "hand": ("realistic detailed human hand, five fingers, natural finger joints, fingernails, correct hand anatomy, sharp focus", "extra fingers, missing fingers, fused fingers, mutated hand, deformed hand, claw, blurry hand, bad anatomy"),
    "foot": ("realistic detailed human foot, natural ankle and heel, toes, correct foot anatomy, sharp focus", "missing foot, cut off foot, extra toes, fused toes, deformed foot, blurry foot, bad anatomy"),
}

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def log(*lines):
    print("\n".join(lines), flush=True)


def log_error(title):
    log("", SEP, title, SEP)
    traceback.print_exc()
    log(SEP, "")


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def copy_json(data):
    return json.loads(json.dumps(data))


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def distance(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def to_pixel(point):
    return int(round(point[0])), int(round(point[1]))


def bold(size):
    return ctk.CTkFont(size=size, weight="bold")


def show_image(image, label, size=(700, 500)):
    preview = image.copy()
    preview.thumbnail(size, LANCZOS)
    photo = ctk.CTkImage(light_image=preview, dark_image=preview, size=preview.size)
    label.configure(image=photo, text="")
    label.image = photo


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("JSON root must be an object.")
    defaults = read_json(DEFAULT_CONFIG_PATH)
    if not isinstance(defaults, dict):
        raise ValueError("Default config JSON root must be an object.")

    config = {"checkpoint_path": CHECKPOINT_PATH, "negative_embeddings": [], "loras": [], **defaults, **config}

    embeddings = config["negative_embeddings"]
    if not isinstance(embeddings, list) or not all(isinstance(path, str) for path in embeddings):
        raise ValueError('"negative_embeddings" must be a list of file paths.')

    loras = config["loras"]
    good_lora = lambda lora: isinstance(lora, dict) and isinstance(lora.get("path"), str) and is_number(lora.get("weight", 1.0))
    if not isinstance(loras, list) or not all(good_lora(lora) for lora in loras):
        raise ValueError('"loras" must be a list like [{"path": "...", "weight": 0.5}].')

    for key in STRING_KEYS:
        if not isinstance(config[key], str):
            raise ValueError(f'"{key}" must be a string.')
    for key in NUMBER_KEYS:
        if not is_number(config[key]):
            raise ValueError(f'"{key}" must be a number.')
    for key in INT_KEYS:
        config[key] = int(config[key])

    if config["body_steps"] < 1 or config["face_refinement_steps"] < 1:
        raise ValueError("Step values must be at least 1.")
    if any(config[key] <= 0 for key in ABOVE_ZERO_KEYS) or any(config[key] < 0 for key in STRENGTH_KEYS):
        raise ValueError("Strength, CFG, and crop values contain an invalid number.")
    if any(config[key] < 0 for key in MASK_KEYS):
        raise ValueError("Mask values cannot be negative.")
    return config


def validate_pose(pose_data):
    if not isinstance(pose_data, dict):
        raise ValueError("Pose JSON root must be an object.")
    joints = pose_data.get("joints")
    if not isinstance(joints, dict) or not joints:
        raise ValueError('Pose JSON must contain a non-empty "joints" object.')
    if float(pose_data.get("image_width", 0)) <= 0 or float(pose_data.get("image_height", 0)) <= 0:
        raise ValueError("Pose JSON image dimensions must be positive.")
    for name, point in joints.items():
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            raise ValueError(f'Joint "{name}" must contain [x,y].')
        if not np.isfinite(float(point[0])) or not np.isfinite(float(point[1])):
            raise ValueError(f'Joint "{name}" contains an invalid coordinate.')


def pose_points(pose_data, size):
    width, height = size
    scale_x = width / float(pose_data.get("image_width", width))
    scale_y = height / float(pose_data.get("image_height", height))
    points = {}
    for name, point in pose_data.get("joints", {}).items():
        if name in JOINT_NAMES and isinstance(point, (list, tuple)) and len(point) >= 2:
            points[name] = (float(point[0]) * scale_x, float(point[1]) * scale_y)
    return points


def pose_hands(pose_data, size):
    width, height = size
    scale_x = width / float(pose_data.get("image_width", width))
    scale_y = height / float(pose_data.get("image_height", height))
    hands = {}
    for wrist, points in (pose_data.get("hands") or {}).items():
        if wrist in ("LWrist", "RWrist") and isinstance(points, list) and len(points) == 21:
            hands[wrist] = [(float(p[0]) * scale_x, float(p[1]) * scale_y) if p else None for p in points]
    return hands


def draw_hand(mask, hand, thickness):
    for finger in range(5):
        chain = [hand[0]] + hand[finger * 4 + 1:finger * 4 + 5]
        for a, b in zip(chain, chain[1:]):
            if a and b:
                cv2.line(mask, to_pixel(a), to_pixel(b), 255, thickness)
    palm = [to_pixel(hand[i]) for i in (0, 1, 5, 9, 13, 17) if hand[i]]
    if len(palm) >= 3:
        cv2.fillConvexPoly(mask, cv2.convexHull(np.array(palm, dtype=np.int32)), 255)
    return mask


def render_pose(pose_data, size, details=None):
    width, height = int(size[0]), int(size[1])
    points = pose_points(pose_data, (width, height))
    keypoints = [Keypoint(points[name][0] / width, points[name][1] / height) if name in points else None for name in JOINT_NAMES]
    canvas = draw_bodypose(np.zeros((height, width, 3), dtype=np.uint8), keypoints)
    for name, detail in (details or {}).items():
        detail_keypoints = [Keypoint(p[0] / width, p[1] / height) if p else Keypoint(0, 0) for p in detail]
        canvas = draw_facepose(canvas, detail_keypoints) if name == "face" else draw_handpose(canvas, detail_keypoints)
    return Image.fromarray(canvas)


def move_details(details, source_points, new_points):
    moved = {}
    for name, detail in details.items():
        anchor, pivot = ("Neck", "Nose") if name == "face" else (PARENT_MAP[name], name)
        if not all(joint in source_points and joint in new_points for joint in (anchor, pivot)):
            continue
        old_a, old_p = np.array(source_points[anchor]), np.array(source_points[pivot])
        new_a, new_p = np.array(new_points[anchor]), np.array(new_points[pivot])
        angle = np.arctan2(*(new_p - new_a)[::-1]) - np.arctan2(*(old_p - old_a)[::-1])
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        moved[name] = [tuple(new_p + rotation @ (np.array(p) - old_p)) if p else None for p in detail]
    return moved


def openpose_input(image):
    image = image.convert("RGB")
    scale = MODEL_MAX_SIDE / max(image.size)
    if scale >= 1.0:
        return image
    return image.resize((max(8, int(image.width * scale)), max(8, int(image.height * scale))), LANCZOS)


def work_size(image):
    scale = min(1.0, MODEL_MAX_SIDE / max(image.size), (PIXEL_BUDGET / (image.width * image.height)) ** 0.5)
    width = max(64, int(image.width * scale) // 8 * 8)
    height = max(64, int(image.height * scale) // 8 * 8)
    return width, height


def extract_skeleton(image):
    openpose = OpenposeDetector.from_pretrained(OPENPOSE_MODEL).to(DEVICE)
    skeleton = openpose(openpose_input(image))
    if isinstance(skeleton, tuple):
        skeleton = skeleton[0]
    if not isinstance(skeleton, Image.Image):
        raise RuntimeError("OpenPose did not return a valid PIL image.")
    return skeleton.convert("RGB")


def detect_source_pose(image):
    detector = OpenposeDetector.from_pretrained(OPENPOSE_MODEL)
    poses = detector.detect_poses(np.array(image), include_hand=True, include_face=True)
    del detector
    clear_memory()
    if not poses:
        return {}, {}
    best = max(poses, key=lambda pose: sum(keypoint is not None for keypoint in pose.body.keypoints))
    points = {}
    for name, keypoint in zip(JOINT_NAMES, best.body.keypoints):
        if keypoint is not None:
            points[name] = (keypoint.x * image.width, keypoint.y * image.height)

    def to_pixels(keypoints):
        found = lambda k: k is not None and (k.x > 0.01 or k.y > 0.01)
        return [(k.x * image.width, k.y * image.height) if found(k) else None for k in keypoints or []]

    details = {}
    face = to_pixels(best.face)
    if any(face):
        details["face"] = face
    wrists = [name for name in ("LWrist", "RWrist") if name in points]
    for hand in (to_pixels(best.left_hand), to_pixels(best.right_hand)):
        found = [p for p in hand if p]
        if len(found) >= 5 and wrists:
            center = np.mean(found, axis=0)
            details[min(wrists, key=lambda name: distance(points[name], center))] = hand
    return points, details


def segment_person(image):
    processor = AutoImageProcessor.from_pretrained(SEGFORMER_MODEL)
    model = AutoModelForSemanticSegmentation.from_pretrained(SEGFORMER_MODEL).eval()
    with torch.inference_mode():
        logits = model(**processor(images=image, return_tensors="pt")).logits
        logits = torch.nn.functional.interpolate(logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
    mask = (logits.argmax(dim=1)[0].numpy() != 0).astype(np.uint8) * 255
    del processor, model, logits
    clear_memory()
    return mask


def crop_person(image, person_mask):
    ys, xs = np.nonzero(person_mask)
    if len(xs) == 0:
        return image
    pad = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.05)
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(image.width, xs.max() + pad + 1), min(image.height, ys.max() + pad + 1))
    return image.crop(box)


def body_scale(points, size):
    small = min(size)
    if "RShoulder" in points and "LShoulder" in points:
        scale = distance(points["RShoulder"], points["LShoulder"])
    else:
        hips = [points[name] for name in ("RHip", "LHip") if name in points]
        if "Neck" in points and hips:
            scale = distance(points["Neck"], np.mean(hips, axis=0)) * 0.6
        else:
            scale = small * 0.15
    return min(max(scale, small * 0.05), small * 0.5)


def draw_body_parts(mask, points, joints, scale, thickness_scale=1.0, strict=False):
    thickness = max(8, int(scale * 0.36 * thickness_scale))
    has = (lambda names: set(names) <= joints) if strict else (lambda names: bool(set(names) & joints))

    for a, b in BONES:
        if has((a, b)) and a in points and b in points:
            cv2.line(mask, to_pixel(points[a]), to_pixel(points[b]), 255, thickness)

    for name in joints:
        if name in points:
            radius = thickness * (0.75 if name in END_JOINTS else 0.5)
            cv2.circle(mask, to_pixel(points[name]), int(radius), 255, -1)

    for name in joints & set(END_JOINTS):
        parent = PARENT_MAP[name]
        if name in points and parent in points:
            reach = 0.55 if name.endswith("Wrist") else 0.35
            x, y = points[name]
            px, py = points[parent]
            tip = (x + (x - px) * reach, y + (y - py) * reach)
            cv2.line(mask, to_pixel(points[name]), to_pixel(tip), 255, int(thickness * 1.3))
            cv2.circle(mask, to_pixel(tip), int(thickness * 0.9), 255, -1)
            if name.endswith("Ankle"):
                cv2.circle(mask, to_pixel(points[name]), int(distance(points[name], points[parent]) * 0.4 * thickness_scale), 255, -1)

    if has([name for name in TORSO_JOINTS if name in points]):
        polygon = [to_pixel(points[name]) for name in TORSO_JOINTS if name in points]
        if len(polygon) >= 3:
            cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)

    head = [points[name] for name in HEAD_JOINTS if name in points]
    if head and has([name for name in HEAD_JOINTS + ("Neck",) if name in points]):
        cv2.circle(mask, to_pixel(np.mean(head, axis=0)), int(scale * 0.45 * thickness_scale), 255, -1)

    return mask


def moving_pixels(person_mask, points, moved, scale):
    empty = np.zeros_like(person_mask)
    moving = draw_body_parts(empty.copy(), points, moved, scale, 0.2)
    still = draw_body_parts(empty.copy(), points, set(points) - moved, scale, 0.2, strict=True)
    to_moving = cv2.distanceTransform((moving == 0).astype(np.uint8), cv2.DIST_L2, 5)
    to_still = cv2.distanceTransform((still == 0).astype(np.uint8), cv2.DIST_L2, 5) if still.any() else np.full(to_moving.shape, np.inf, np.float32)
    owned = (person_mask > 0) & (to_moving < to_still) & (to_moving < scale * 0.6)
    return owned.astype(np.uint8) * 255


def erase_background(image, mask, person_mask):
    if not os.path.exists(LAMA_PATH):
        print(f"[ERASE] LaMa not found at {LAMA_PATH}. Using the simple background fill.", flush=True)
        return fill_background(image, mask, person_mask)
    model = torch.jit.load(LAMA_PATH, map_location=DEVICE).eval()
    width, height = image.size
    pad_w, pad_h = (8 - width % 8) % 8, (8 - height % 8) % 8
    pixels = np.pad(np.asarray(image.convert("RGB")), ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    person = cv2.dilate(person_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    holes = np.pad(((mask > 127) | (person > 127)).astype(np.float32), ((0, pad_h), (0, pad_w)))
    with torch.inference_mode():
        image_tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None].float().div(255).to(DEVICE)
        mask_tensor = torch.from_numpy(holes)[None, None].to(DEVICE)
        result = model(image_tensor, mask_tensor)[0].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
    del model, image_tensor, mask_tensor
    clear_memory()
    filled = Image.fromarray(result[:height, :width])
    return Image.composite(filled, image.convert("RGB"), Image.fromarray(mask, "L"))


def fill_background(image, mask, person_mask):
    result = np.asarray(image).astype(np.float32).copy()
    original = result.copy()
    width = result.shape[1]
    unknown = np.maximum(mask, person_mask)
    for y in range(result.shape[0]):
        holes = np.flatnonzero(unknown[y] > 0)
        for run in np.split(holes, np.flatnonzero(np.diff(holes) > 1) + 1) if len(holes) else []:
            left = result[y, run[0] - 1] if run[0] > 0 else None
            right = result[y, run[-1] + 1] if run[-1] + 1 < width else None
            if left is None and right is None:
                continue
            left = right if left is None else left
            right = left if right is None else right
            t = np.linspace(0, 1, len(run) + 2)[1:-1, None]
            result[y, run] = left * (1 - t) + right * t
    blurred = cv2.GaussianBlur(result, (0, 0), 4)
    original[mask > 0] = blurred[mask > 0]
    return Image.fromarray(original.astype(np.uint8))


def moved_joints(source_points, new_points, size, config):
    limit = min(size) * float(config["moved_joint_threshold"])
    moved = set()
    for name in JOINT_NAMES:
        if name in source_points and name in new_points and distance(new_points[name], source_points[name]) > limit:
            moved.add(name)
    return moved


def build_inpaint_masks(person_mask, pose_data, source_points, config, source_hands=None):
    size = (person_mask.shape[1], person_mask.shape[0])
    new_points = pose_points(pose_data, size)
    moved = moved_joints(source_points, new_points, size, config) if source_points else set()
    new_hands = pose_hands(pose_data, size)
    limit = min(size) * float(config["moved_joint_threshold"])
    for wrist, hand in new_hands.items():
        old = (source_hands or {}).get(wrist)
        if wrist in source_points and (old is None or any(p and q and distance(p, q) > limit for p, q in zip(hand, old))):
            moved.add(wrist)
    expand = max(1, int(min(size) * float(config["body_mask_expand"])))
    grow = lambda region, radius: cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)))
    repaint_face = True
    erase = None
    seam = np.zeros_like(person_mask)

    if moved:
        old_scale = body_scale(source_points, size)
        owned = moving_pixels(person_mask, source_points, moved, old_scale)
        kept = np.minimum(person_mask, 255 - owned)
        old_limbs = np.maximum(draw_body_parts(np.zeros_like(person_mask), source_points, moved, old_scale), owned)
        erase = np.minimum(grow(old_limbs, expand), 255 - kept)
        band = max(2, expand // 2)
        seam = np.maximum(np.minimum(grow(erase, band), kept), np.minimum(grow(kept, band), erase))
        new_scale = body_scale(new_points, size)
        region = draw_body_parts(np.zeros_like(person_mask), new_points, moved, new_scale)
        for wrist, hand in new_hands.items():
            if wrist in moved:
                region = draw_hand(region, hand, max(6, int(new_scale * 0.12)))
        repaint_face = bool(moved & set(HEAD_JOINTS + ("Neck",)))
        print(f"[MASK] Moved joints: {', '.join(sorted(moved))}. Old limbs are erased, only the new limbs are repainted.", flush=True)
    elif person_mask.any():
        print("[MASK] Could not compare with the source pose. Repainting the whole person.", flush=True)
        new_body = draw_body_parts(np.zeros_like(person_mask), new_points, set(new_points), body_scale(new_points, size))
        region = np.maximum(person_mask, new_body)
    else:
        print("[MASK] No person found by segmentation. Regenerating the whole image.", flush=True)
        full = Image.new("L", size, 255)
        return None, full, full, repaint_face

    feather = max(1, int(min(size) * float(config["mask_feather"])))
    mask = np.maximum(grow(region, expand), seam)
    core = np.maximum(grow(region, expand // 2), seam)
    blend = np.maximum(np.minimum(cv2.GaussianBlur(core, (0, 0), feather), mask), region)
    return erase, Image.fromarray(mask, "L"), Image.fromarray(blend, "L"), repaint_face


def new_face_analyzer():
    analyzer = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    analyzer.prepare(ctx_id=0, det_size=(640, 640))
    return analyzer


def largest_face(image, analyzer):
    faces = analyzer.get(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    if not faces:
        return None
    return max(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))


def square_face_crop(image, face, scale):
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    size = max(128, int(max(1, x2 - x1, y2 - y1) * float(scale)))
    left = (x1 + x2) // 2 - size // 2
    top = (y1 + y2) // 2 - size // 2
    crop = Image.new("RGB", (size, size), "white")
    box = (max(0, left), max(0, top), min(image.width, left + size), min(image.height, top + size))
    if box[2] > box[0] and box[3] > box[1]:
        crop.paste(image.crop(box), (max(0, -left), max(0, -top)))
    face_rect = (x1 - left, y1 - top, x2 - left, y2 - top)
    crop_box = (left, top, left + size, top + size)
    return crop, face_rect, crop_box


def source_face_crop(image):
    analyzer = new_face_analyzer()
    face = largest_face(image, analyzer)
    del analyzer
    clear_memory()
    if face is None:
        return None
    return square_face_crop(image, face, 1.5)[0]


def face_blend_mask(size, face_rect, config):
    x1, y1, x2, y2 = face_rect
    expand_x = int(max(1, x2 - x1) * float(config["face_mask_expand_x"]))
    expand_y = int(max(1, y2 - y1) * float(config["face_mask_expand_y"]))
    mask = Image.new("L", (size, size), 0)
    ellipse = (max(0, x1 - expand_x), max(0, y1 - expand_y), min(size, x2 + expand_x), min(size, y2 + expand_y))
    ImageDraw.Draw(mask).ellipse(ellipse, fill=255)
    return mask.filter(ImageFilter.GaussianBlur(max(1, int(size * float(config["face_mask_feather"])))))


def embedding_token(path):
    return f"<{os.path.splitext(os.path.basename(path))[0]}>"


def negative_prompt_text(config, text):
    tokens = [embedding_token(path) for path in config["negative_embeddings"]]
    return ", ".join(tokens + [text])


def truncate_prompt(pipe, text):
    tokens = pipe.tokenizer(text, truncation=True, max_length=pipe.tokenizer.model_max_length, return_tensors="pt").input_ids[0]
    return pipe.tokenizer.decode(tokens, skip_special_tokens=True)


def load_pipeline(pipeline_class, config, **kwargs):
    pipe = pipeline_class.from_single_file(config["checkpoint_path"], torch_dtype=torch.float16, use_safetensors=True, **kwargs)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    for path in config["negative_embeddings"]:
        pipe.load_textual_inversion(path, token=embedding_token(path))
    if config["loras"]:
        names = [f"lora_{index}" for index in range(len(config["loras"]))]
        for name, lora in zip(names, config["loras"]):
            pipe.load_lora_weights(lora["path"], adapter_name=name)
        pipe.set_adapters(names, adapter_weights=[float(lora.get("weight", 1.0)) for lora in config["loras"]])
    return pipe


def attach_ip_adapter(pipe, weight_names, scales):
    pipe.load_ip_adapter(IP_ADAPTER_REPO, subfolder="models", weight_name=weight_names)
    pipe.set_ip_adapter_scale(scales)
    pipe.enable_model_cpu_offload()


def generate_body(config, source_img, inpaint_mask, skeleton_img, references, scales):
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_MODEL, torch_dtype=torch.float16)
    print("[4/9] ControlNet loaded.", flush=True)

    pipe = load_pipeline(StableDiffusionControlNetInpaintPipeline, config, controlnet=controlnet)
    print(f"[5/9] Stable Diffusion inpainting loaded: {os.path.basename(config['checkpoint_path'])}", flush=True)

    weights = [IP_ADAPTER_BODY, IP_ADAPTER_FACE][:len(references)]
    attach_ip_adapter(pipe, weights, scales)
    clear_memory()
    print("[6/9] IP-Adapters loaded.", flush=True)

    prompt = truncate_prompt(pipe, config["positive_prompt"])
    negative = truncate_prompt(pipe, negative_prompt_text(config, config["negative_prompt"]))
    generator = torch.Generator(device=DEVICE).manual_seed(int(config["seed"]))
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=source_img,
            mask_image=inpaint_mask,
            control_image=skeleton_img,
            ip_adapter_image=references,
            num_inference_steps=int(config["body_steps"]),
            guidance_scale=float(config["body_guidance_scale"]),
            controlnet_conditioning_scale=float(config["openpose_strength"]),
            width=source_img.width,
            height=source_img.height,
            generator=generator,
        ).images[0]
    return result.convert("RGB")


def load_full_image(path):
    with Image.open(path) as file:
        image, _ = flatten_alpha(ImageOps.exif_transpose(file))
    image = image.convert("RGB")
    scale = FULL_MAX_SIDE / max(image.size)
    if scale < 1.0:
        image = image.resize((int(image.width * scale), int(image.height * scale)), LANCZOS)
    return image


def new_upscaler():
    if not os.path.exists(ESRGAN_PATH):
        print(f"[UPSCALE] Real-ESRGAN not found at {ESRGAN_PATH}. Using plain resizing.", flush=True)
        return None
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    network = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    return RealESRGANer(scale=4, model_path=ESRGAN_PATH, model=network, tile=256, half=True, device=torch.device(DEVICE))


def paste_upscaled(full, small, mask, upscaler):
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    if len(xs) == 0:
        return full
    sx, sy = full.width / small.width, full.height / small.height
    left, top = max(0, xs.min() - 8), max(0, ys.min() - 8)
    right, bottom = min(small.width, xs.max() + 9), min(small.height, ys.max() + 9)
    box = (int(left * sx), int(top * sy), int(round(right * sx)), int(round(bottom * sy)))
    size = (box[2] - box[0], box[3] - box[1])
    crop = small.crop((left, top, right, bottom))
    patch = crop.resize(size, LANCZOS)
    if upscaler is not None:
        output = upscaler.enhance(np.asarray(crop)[:, :, ::-1], outscale=4)[0]
        sharp = Image.fromarray(np.ascontiguousarray(output[:, :, ::-1])).resize(size, LANCZOS)
        patch = Image.blend(patch, sharp, ESRGAN_MIX)
    alpha = mask.crop((left, top, right, bottom)).resize(size, Image.Resampling.BILINEAR)
    full.paste(Image.composite(patch, full.crop(box), alpha), box[:2])
    return full


def tile_starts(start, end, length, tile):
    if length <= tile:
        return [0]
    starts = list(range(start, max(start, end - tile) + 1, tile - DETAIL_OVERLAP))
    if starts[-1] + tile < end:
        starts.append(end - tile)
    return sorted({min(max(0, s), length - tile) for s in starts})


def tile_window(box, image_size, ramp):
    x0, y0, x1, y1 = box
    xs = np.arange(x0, x1)
    ys = np.arange(y0, y1)
    fade_x = np.minimum(np.where(x0 > 0, xs - x0, ramp), np.where(x1 < image_size[0], x1 - 1 - xs, ramp))
    fade_y = np.minimum(np.where(y0 > 0, ys - y0, ramp), np.where(y1 < image_size[1], y1 - 1 - ys, ramp))
    return np.clip(np.minimum.outer(fade_y, fade_x) / ramp, 0, 1)


def refine_details(config, image, blend_mask):
    strength = float(config["detail_strength"])
    if strength <= 0:
        return image
    mask = np.asarray(blend_mask.resize(image.size, Image.Resampling.BILINEAR))
    ys, xs = np.nonzero(mask > 8)
    if len(xs) == 0:
        return image
    tile_w, tile_h = min(DETAIL_TILE, image.width // 8 * 8), min(DETAIL_TILE, image.height // 8 * 8)
    boxes = []
    for y in tile_starts(int(ys.min()), int(ys.max()) + 1, image.height, tile_h):
        for x in tile_starts(int(xs.min()), int(xs.max()) + 1, image.width, tile_w):
            if mask[y:y + tile_h, x:x + tile_w].max() > 16:
                boxes.append((x, y, x + tile_w, y + tile_h))

    pipe = load_pipeline(StableDiffusionInpaintPipeline, config)
    pipe.enable_model_cpu_offload()
    prompt = truncate_prompt(pipe, config["positive_prompt"])
    negative = truncate_prompt(pipe, negative_prompt_text(config, config["negative_prompt"]))
    result = image.copy()
    for index, box in enumerate(boxes, 1):
        print(f"[DETAIL] Refining tile {index}/{len(boxes)}...", flush=True)
        crop = result.crop(box)
        tile_mask = mask[box[1]:box[3], box[0]:box[2]]
        generator = torch.Generator(device=DEVICE).manual_seed(int(config["seed"]) + index)
        with torch.inference_mode():
            refined = pipe(
                prompt=prompt,
                negative_prompt=negative,
                image=crop,
                mask_image=Image.fromarray(tile_mask, "L"),
                strength=strength,
                guidance_scale=float(config["body_guidance_scale"]),
                num_inference_steps=int(config["body_steps"]),
                width=tile_w,
                height=tile_h,
                generator=generator,
            ).images[0].convert("RGB")
        alpha = (tile_mask / 255.0) * tile_window(box, image.size, DETAIL_OVERLAP // 2)
        result.paste(Image.composite(refined, crop, Image.fromarray((alpha * 255).astype(np.uint8), "L")), box[:2])
    del pipe
    clear_memory()
    return result


def find_parts(pose_data, details, size, blend_mask):
    points = pose_points(pose_data, size)
    mask = np.asarray(blend_mask)
    parts = []
    for kind, end, parent, reach in (("hand", "LWrist", "LElbow", 0.35), ("hand", "RWrist", "RElbow", 0.35), ("foot", "LAnkle", "LKnee", 0.15), ("foot", "RAnkle", "RKnee", 0.15)):
        if end not in points or parent not in points:
            continue
        end_point, parent_point = np.array(points[end]), np.array(points[parent])
        limb = max(distance(end_point, parent_point), min(size) * 0.05)
        fingers = [p for p in details.get(end) or [] if p] if kind == "hand" else []
        if fingers:
            spread = np.array(fingers + [tuple(end_point)])
            center = spread.mean(axis=0)
            radius = max(np.linalg.norm(spread - center, axis=1).max() * 1.25, limb * 0.3)
        else:
            center = end_point + (end_point - parent_point) * reach
            radius = limb * 0.45
        covered = lambda p: mask[int(np.clip(p[1], 0, size[1] - 1)), int(np.clip(p[0], 0, size[0] - 1))] > 127
        if covered(center) and covered(parent_point):
            parts.append((kind, end, tuple(center), float(radius)))
    return parts


def refine_parts(config, image, pose_data, details, size, blend_mask):
    parts = find_parts(pose_data, details, size, blend_mask)
    strengths = {"hand": float(config["hand_refinement_strength"]), "foot": float(config["foot_refinement_strength"])}
    parts = [part for part in parts if strengths[part[0]] > 0]
    if not parts:
        return image
    sx, sy = image.width / size[0], image.height / size[1]
    full_details = {name: [(p[0] * sx, p[1] * sy) if p else None for p in detail] for name, detail in details.items()}
    control_full = render_pose(pose_data, image.size, full_details).convert("RGB")
    blend_full = np.asarray(blend_mask.resize(image.size, Image.Resampling.BILINEAR))

    controlnet = ControlNetModel.from_pretrained(CONTROLNET_MODEL, torch_dtype=torch.float16)
    pipe = load_pipeline(StableDiffusionControlNetInpaintPipeline, config, controlnet=controlnet)
    pipe.enable_model_cpu_offload()
    result = image.copy()
    for index, (kind, end, center, radius) in enumerate(parts, 1):
        print(f"[PARTS] Redrawing {end.replace('Wrist', ' hand').replace('Ankle', ' foot')} at {PART_SIZE}x{PART_SIZE}...", flush=True)
        cx, cy, r = center[0] * sx, center[1] * sy, radius * (sx + sy) / 2
        half = int(min(max(r * 1.6, 48), min(image.size) / 2))
        left = int(np.clip(cx - half, 0, image.width - half * 2))
        top = int(np.clip(cy - half, 0, image.height - half * 2))
        box = (left, top, left + half * 2, top + half * 2)
        mask = np.zeros((half * 2, half * 2), dtype=np.uint8)
        hand = full_details.get(end) if kind == "hand" else None
        if hand and hand[0] is not None:
            local = [(p[0] - left, p[1] - top) if p else None for p in hand]
            mask = cv2.dilate(draw_hand(mask, local, max(4, int(r * 0.25))), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(r * 0.5) | 1, int(r * 0.5) | 1)))
        else:
            cv2.circle(mask, (int(cx - left), int(cy - top)), int(r), 255, -1)
        mask = np.minimum(mask, cv2.dilate(blend_full[top:top + half * 2, left:left + half * 2], np.ones((9, 9), np.uint8)))
        if mask.max() == 0:
            continue
        prompt, negative = PART_PROMPTS[kind]
        generator = torch.Generator(device=DEVICE).manual_seed(int(config["seed"]) + index)
        with torch.inference_mode():
            redrawn = pipe(
                prompt=truncate_prompt(pipe, f"{prompt}, {config['positive_prompt']}"),
                negative_prompt=truncate_prompt(pipe, negative_prompt_text(config, f"{negative}, {config['negative_prompt']}")),
                image=result.crop(box).resize((PART_SIZE, PART_SIZE), LANCZOS),
                mask_image=Image.fromarray(mask, "L").resize((PART_SIZE, PART_SIZE), Image.Resampling.BILINEAR),
                control_image=control_full.crop(box).resize((PART_SIZE, PART_SIZE), LANCZOS),
                strength=strengths[kind],
                num_inference_steps=int(config["body_steps"]),
                guidance_scale=float(config["body_guidance_scale"]),
                controlnet_conditioning_scale=float(config["openpose_strength"]),
                width=PART_SIZE,
                height=PART_SIZE,
                generator=generator,
            ).images[0].convert("RGB").resize((half * 2, half * 2), LANCZOS)
        soft = cv2.GaussianBlur(mask, (0, 0), max(2, half / 24))
        result.paste(Image.composite(redrawn, result.crop(box), Image.fromarray(np.minimum(soft, mask), "L")), box[:2])
    del pipe, controlnet
    clear_memory()
    return result


def finish_full_resolution(full, cleaned, erase_mask, body, blend_mask):
    if full.width <= cleaned.width * 1.05:
        return Image.composite(body, cleaned, blend_mask)
    upscaler = new_upscaler()
    full = full.copy()
    if erase_mask is not None:
        paste_upscaled(full, cleaned, Image.fromarray(cv2.GaussianBlur(erase_mask, (0, 0), 2), "L"), upscaler)
    paste_upscaled(full, body, blend_mask, upscaler)
    del upscaler
    clear_memory()
    return full


def refine_face(generated_image, source_image, config):
    print("[FACE] Detecting source and generated faces...", flush=True)
    analyzer = new_face_analyzer()
    source_face = largest_face(source_image, analyzer)
    generated_face = largest_face(generated_image, analyzer)
    del analyzer
    clear_memory()
    if source_face is None or generated_face is None:
        print("[FACE] Face detection incomplete. Skipping face refinement.", flush=True)
        return generated_image

    crop_scale = float(config["face_crop_scale"])
    source_crop = square_face_crop(source_image, source_face, crop_scale)[0].resize((FACE_SIZE, FACE_SIZE), LANCZOS)
    generated_crop, face_rect, box = square_face_crop(generated_image, generated_face, crop_scale)
    generated_crop = generated_crop.resize((FACE_SIZE, FACE_SIZE), LANCZOS)

    crop_width = max(1, box[2] - box[0])
    crop_height = max(1, box[3] - box[1])
    sx, sy = FACE_SIZE / crop_width, FACE_SIZE / crop_height
    scaled_rect = (int(round(face_rect[0] * sx)), int(round(face_rect[1] * sy)), int(round(face_rect[2] * sx)), int(round(face_rect[3] * sy)))
    face_mask = face_blend_mask(FACE_SIZE, scaled_rect, config)

    pipe = load_pipeline(StableDiffusionInpaintPipeline, config)
    attach_ip_adapter(pipe, [IP_ADAPTER_FACE], [float(config["face_refinement_ip_scale"])])
    prompt = truncate_prompt(pipe, FACE_PROMPT)
    negative = truncate_prompt(pipe, negative_prompt_text(config, FACE_NEGATIVE))
    generator = torch.Generator(device=DEVICE).manual_seed(int(config["seed"]))
    with torch.inference_mode():
        refined_crop = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=generated_crop,
            mask_image=face_mask,
            ip_adapter_image=[source_crop],
            strength=float(config["face_refinement_strength"]),
            guidance_scale=float(config["face_refinement_cfg"]),
            num_inference_steps=int(config["face_refinement_steps"]),
            generator=generator,
        ).images[0].convert("RGB")
    del pipe
    clear_memory()

    left, top = max(0, box[0]), max(0, box[1])
    right, bottom = min(generated_image.width, box[2]), min(generated_image.height, box[3])
    if right <= left or bottom <= top:
        return generated_image

    crop_left, crop_top = left - box[0], top - box[1]
    region = (
        int(round(crop_left * FACE_SIZE / crop_width)),
        int(round(crop_top * FACE_SIZE / crop_height)),
        int(round((crop_left + right - left) * FACE_SIZE / crop_width)),
        int(round((crop_top + bottom - top) * FACE_SIZE / crop_height)),
    )
    target_size = (right - left, bottom - top)
    new_face = refined_crop.crop(region).resize(target_size, LANCZOS)
    old_face = generated_image.crop((left, top, right, bottom))
    blend = face_mask.crop(region).resize(target_size, LANCZOS)

    result = generated_image.copy()
    result.paste(Image.composite(new_face, old_face, blend), (left, top))
    print("[FACE] Face refinement composited only inside the feathered face mask.", flush=True)
    return result


def build_comparison(images):
    panel, label_height, gap, margin = 512, 48, 20, 20
    width = margin * 2 + panel * len(images) + gap * (len(images) - 1)
    height = margin * 2 + panel + label_height
    comparison = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(comparison)
    for index, (title, image) in enumerate(images):
        preview = image.convert("RGB").copy()
        preview.thumbnail((panel, panel), LANCZOS)
        x = margin + index * (panel + gap)
        comparison.paste(preview, (x + (panel - preview.width) // 2, margin + (panel - preview.height) // 2))
        text_box = draw.textbbox((0, 0), title)
        draw.text((x + (panel - (text_box[2] - text_box[0])) // 2, margin + panel + 12), title, fill="black")
    return comparison


class ConsoleRedirect:
    def __init__(self, target_queue, stream_name):
        self.target_queue = target_queue
        self.stream_name = stream_name
        self.original_stream = getattr(sys, stream_name)

    def write(self, text):
        if text:
            self.target_queue.put(text)

    def flush(self):
        try:
            self.original_stream.flush()
        except Exception:
            pass

    def isatty(self):
        return False


class PoseChangerApp(SDIdealImageMixin):
    def __init__(self, root):
        self.root = root
        self.source_path = None
        self.source_image = None
        self.skeleton_image = None
        self.skeleton_pose_data = None
        self.result_image = None
        self.editor_window = None
        self.skeleton_id = 0
        self.skeleton_lock = threading.Lock()
        self.extracting = False
        self.generating = False
        self.config = {}
        self.config_path = DEFAULT_CONFIG_PATH
        self.console_queue = queue.Queue()
        self.cards = {}

        sys.stdout = ConsoleRedirect(self.console_queue, "stdout")
        sys.stderr = ConsoleRedirect(self.console_queue, "stderr")
        os.makedirs(CONFIG_DIR, exist_ok=True)
        self.load_config_file(DEFAULT_CONFIG_PATH)

        root.title("AI Pose Changer")
        root.minsize(1100, 720)
        root.state("zoomed")
        self.build_ui()
        self.refresh_config_files()
        self.refresh()
        self.poll_console()
        root.after(100, lambda: root.state("zoomed"))

    def build_ui(self):
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)
        self.build_sidebar()

        main = ctk.CTkFrame(self.root, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=12)
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)
        self.build_image_cards(main)
        self.build_bottom_tabs(main)

    def build_sidebar(self):
        side = ctk.CTkFrame(self.root, width=300, corner_radius=12)
        side.grid(row=0, column=0, sticky="nsw", padx=(12, 6), pady=12)
        side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1)
        side.grid_rowconfigure(5, weight=1)

        ctk.CTkLabel(side, text="Pose Changer", font=bold(24)).grid(row=0, column=0, sticky="w", padx=20, pady=(22, 0))
        ctk.CTkLabel(side, text="Change a person's pose in 3 steps", text_color="gray60").grid(row=1, column=0, sticky="w", padx=20, pady=(0, 16))

        self.step_labels = []
        steps = [
            ("Upload photo", "Pick a clear photo of one person.", "Upload Image", self.load_source, {}),
            ("Pose the skeleton", "Drag the joints into the new pose, then press Apply.", "Edit Skeleton", self.open_skeleton_editor, {}),
            ("Generate", "Create the image with the new pose.", "Generate", self.start_processing, {"fg_color": "#2b8cbe", "hover_color": "#236f96"}),
        ]
        self.step_buttons = []
        for index, (title, hint, button_text, command, options) in enumerate(steps):
            box = ctk.CTkFrame(side, corner_radius=10)
            box.grid(row=2 + index, column=0, sticky="ew", padx=14, pady=6)
            box.grid_columnconfigure(0, weight=1)
            label = ctk.CTkLabel(box, text=f"{index + 1}   {title}", font=bold(15), anchor="w")
            label.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 0))
            ctk.CTkLabel(box, text=hint, text_color="gray60", anchor="w", justify="left", wraplength=240).grid(row=1, column=0, sticky="ew", padx=12)
            button = ctk.CTkButton(box, text=button_text, command=command, height=38, **options)
            button.grid(row=2, column=0, sticky="ew", padx=12, pady=(8, 12))
            self.step_labels.append(label)
            self.step_buttons.append(button)
        self.btn_upload, self.btn_edit, self.btn_run = self.step_buttons

        chain_box = ctk.CTkFrame(side, corner_radius=10)
        chain_box.grid(row=5, column=0, sticky="sew", padx=14, pady=6)
        chain_box.grid_columnconfigure(0, weight=1)
        self.chain_var = ctk.BooleanVar(value=bool(self.config.get("chain_to_app", False)))
        ctk.CTkSwitch(chain_box, text="Send result to DiffuVision", variable=self.chain_var, command=self.toggle_chain, font=bold(13)).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 2))
        self.chain_hint = ctk.CTkLabel(chain_box, text="", text_color="gray60", anchor="w", justify="left", wraplength=240)
        self.chain_hint.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 10))
        self.update_chain_hint()

        status_box = ctk.CTkFrame(side, fg_color="transparent")
        status_box.grid(row=6, column=0, sticky="ew", padx=20, pady=(0, 8))
        status_box.grid_columnconfigure(0, weight=1)
        self.status_label = ctk.CTkLabel(status_box, text="Ready", anchor="w", justify="left", wraplength=250)
        self.status_label.grid(row=0, column=0, sticky="ew")
        self.progress = ctk.CTkProgressBar(status_box, mode="indeterminate", height=6)
        self.progress.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.progress.grid_remove()

        self.btn_save = ctk.CTkButton(side, text="Save Comparison Image", command=self.save_comparison_image, height=38, fg_color="transparent", border_width=1)
        self.btn_save.grid(row=7, column=0, sticky="ew", padx=14, pady=(8, 16))

    def build_image_cards(self, parent):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        row.grid_rowconfigure(0, weight=1)
        for column in (0, 2, 4):
            row.grid_columnconfigure(column, weight=1, uniform="cards")

        cards = [
            ("source", "Original", "Upload an image to start"),
            ("skeleton", "ControlNet Pose", "The detected pose appears here"),
            ("result", "Result", "Your new image appears here"),
        ]
        for index, (key, title, placeholder) in enumerate(cards):
            if index:
                ctk.CTkLabel(row, text="→", font=bold(22), text_color="gray50").grid(row=0, column=index * 2 - 1, padx=2)
            card = ctk.CTkFrame(row, corner_radius=12)
            card.grid(row=0, column=index * 2, sticky="nsew")
            card.grid_rowconfigure(1, weight=1)
            card.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(card, text=title, font=bold(16)).grid(row=0, column=0, pady=(12, 4))
            holder = ctk.CTkFrame(card, fg_color="transparent")
            holder.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
            label = ctk.CTkLabel(holder, text=placeholder, text_color="gray60")
            label.place(relx=0.5, rely=0.5, anchor="center")
            self.cards[key] = {"holder": holder, "label": label, "placeholder": placeholder, "image": None, "job": None}
            holder.bind("<Configure>", lambda event, k=key: self.schedule_card(k))

    def build_bottom_tabs(self, parent):
        tabs = ctk.CTkTabview(parent, corner_radius=12, height=250)
        tabs.grid(row=1, column=0, sticky="ew")
        console_tab = tabs.add("Console")
        settings_tab = tabs.add("Settings")

        console_tab.grid_rowconfigure(0, weight=1)
        console_tab.grid_columnconfigure(0, weight=1)
        self.console_text = ctk.CTkTextbox(console_tab, wrap="none", font=("Consolas", 11), fg_color="#000000", text_color="#f0f0f0")
        self.console_text.grid(row=0, column=0, sticky="nsew")
        ctk.CTkButton(console_tab, text="Clear", command=self.clear_console, width=70, height=26).grid(row=0, column=0, sticky="ne", padx=18, pady=6)

        settings_tab.grid_rowconfigure(1, weight=1)
        settings_tab.grid_columnconfigure(0, weight=1)
        bar = ctk.CTkFrame(settings_tab, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        bar.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(bar, text="Preset:").grid(row=0, column=0, padx=(0, 8))
        self.config_name_var = ctk.StringVar(value="default.json")
        self.config_dropdown = ctk.CTkComboBox(bar, values=["default.json"], variable=self.config_name_var, command=self.on_config_selected, width=240)
        self.config_dropdown.grid(row=0, column=1, sticky="w")
        ctk.CTkButton(bar, text="Apply", command=self.apply_config, width=90).grid(row=0, column=2, padx=4)
        ctk.CTkButton(bar, text="Save", command=self.save_config, width=90).grid(row=0, column=3, padx=(4, 0))
        self.config_text = ctk.CTkTextbox(settings_tab, wrap="word", font=("Consolas", 12))
        self.config_text.grid(row=1, column=0, sticky="nsew")
        self.show_config_text()

    def schedule_card(self, key):
        card = self.cards[key]
        if card["job"]:
            self.root.after_cancel(card["job"])
        card["job"] = self.root.after(80, lambda: self.render_card(key))

    def set_card(self, key, image=None, text=None):
        card = self.cards[key]
        card["image"] = image
        if text:
            card["placeholder"] = text
        self.render_card(key)

    def render_card(self, key):
        card = self.cards[key]
        card["job"] = None
        label = card["label"]
        if card["image"] is None:
            label.configure(image=None, text=card["placeholder"])
            label._label.configure(image="")
            label.image = None
            return
        holder = card["holder"]
        scaling = ctk.ScalingTracker.get_widget_scaling(holder)
        width = max(50, int(holder.winfo_width() / scaling))
        height = max(50, int(holder.winfo_height() / scaling))
        preview = card["image"].copy()
        preview.thumbnail((width, height), LANCZOS)
        photo = ctk.CTkImage(light_image=preview, dark_image=preview, size=preview.size)
        label.configure(image=photo, text="")
        label.image = photo

    def refresh(self):
        busy = self.extracting or self.generating
        has_skeleton = self.skeleton_image is not None and self.editor_window is None
        self.set_enabled(self.btn_upload, not self.generating)
        self.set_enabled(self.btn_edit, has_skeleton and not busy)
        self.set_enabled(self.btn_run, self.skeleton_pose_data is not None and not busy)
        self.btn_save.configure(state="normal" if self.result_image is not None and not busy else "disabled")

        done = [self.source_image is not None, self.skeleton_pose_data is not None, self.result_image is not None]
        titles = ["Upload photo", "Pose the skeleton", "Generate"]
        for index, label in enumerate(self.step_labels):
            mark = "✓" if done[index] else str(index + 1)
            label.configure(text=f"{mark}   {titles[index]}", text_color="#4caf50" if done[index] else ("gray10", "gray90"))

        if busy:
            self.progress.grid()
            self.progress.start()
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def set_enabled(self, button, enabled):
        if not hasattr(button, "normal_color"):
            button.normal_color = button.cget("fg_color")
        color = button.normal_color if enabled else ("gray75", "gray30")
        button.configure(state="normal" if enabled else "disabled", fg_color=color)

    def poll_console(self):
        try:
            while True:
                self.console_text.insert("end", self.console_queue.get_nowait())
                self.console_text.see("end")
        except queue.Empty:
            pass
        self.root.after(50, self.poll_console)

    def clear_console(self):
        self.console_text.delete("1.0", "end")

    def status(self, text):
        def update():
            self.status_label.configure(text=text)
            self.root.title(f"AI Pose Changer - {text}")
        self.root.after(0, update)

    def show_config_text(self):
        self.config_text.delete("1.0", "end")
        self.config_text.insert("1.0", json.dumps(self.config, indent=4))

    def config_error(self, error, title="Invalid JSON"):
        print(f"[CONFIG ERROR] {error}", flush=True)
        messagebox.showerror(title, str(error))

    def load_config_file(self, path):
        try:
            if os.path.exists(path):
                self.config = validate_config(read_json(path))
            else:
                self.config = validate_config({})
                write_json(self.config, path)
            self.config_path = path
        except Exception:
            self.config = {}
            self.config_path = DEFAULT_CONFIG_PATH

    def refresh_config_files(self):
        files = sorted(name for name in os.listdir(CONFIG_DIR) if name.lower().endswith(".json"))
        if "default.json" not in files:
            files.insert(0, "default.json")
        self.config_dropdown.configure(values=files)
        selected = os.path.basename(self.config_path)
        self.config_name_var.set(selected if selected in files else "default.json")

    def chain_config_path(self):
        return str(self.config.get("chain_config") or chain_bridge.DEFAULT_CHAIN_CONFIG)

    def update_chain_hint(self):
        if self.chain_var.get():
            text = f"After generating, DiffuVision (app.py) inpaints the result with {self.chain_config_path()}."
        else:
            text = "Off: the result stays in Pose Changer."
        self.chain_hint.configure(text=text)

    def toggle_chain(self):
        try:
            self.read_config_editor()
        except Exception:
            self.update_chain_hint()
            return
        self.config["chain_to_app"] = bool(self.chain_var.get())
        self.config.setdefault("chain_config", chain_bridge.DEFAULT_CHAIN_CONFIG)
        self.show_config_text()
        self.update_chain_hint()
        print(f"[CHAIN] Send to DiffuVision: {'ON' if self.chain_var.get() else 'OFF'}", flush=True)

    def on_config_selected(self, name):
        path = os.path.join(CONFIG_DIR, name)
        try:
            self.config = validate_config(read_json(path))
            self.config_path = path
            self.chain_var.set(bool(self.config.get("chain_to_app", False)))
            self.update_chain_hint()
            self.show_config_text()
            print(f"[CONFIG] Loaded {path}.", flush=True)
        except Exception as error:
            self.config_error(error, "Config Error")

    def read_config_editor(self, save=False):
        self.config = validate_config(json.loads(self.config_text.get("1.0", "end").strip()))
        if save:
            write_json(self.config, self.config_path)
        self.show_config_text()
        return self.config

    def apply_config(self):
        try:
            self.read_config_editor()
            self.status("Settings applied.")
            print("[CONFIG] JSON configuration applied.", flush=True)
        except Exception as error:
            self.config_error(error)

    def save_config(self):
        try:
            self.read_config_editor(save=True)
            self.refresh_config_files()
            self.status("Settings saved.")
            print(f"[CONFIG] Saved {self.config_path}.", flush=True)
        except Exception as error:
            self.config_error(error)

    def load_source(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg *.webp *.bmp")])
        if not path:
            return
        try:
            image = Image.open(path).convert("RGB")
            image.load()
        except Exception:
            messagebox.showerror("Image Error", "Could not load the selected image.")
            return

        self.source_path = path
        self.source_image = image
        self.result_image = None
        self.skeleton_image = None
        self.skeleton_pose_data = None
        self.extracting = True
        with self.skeleton_lock:
            self.skeleton_id += 1
            skeleton_id = self.skeleton_id

        self.set_card("source", image)
        self.set_card("skeleton", None, "Detecting pose...")
        self.set_card("result", None, "Your new image appears here")
        self.refresh()
        self.status("Detecting the pose in your photo...")
        print(f"[INPUT] Source image: {path}", flush=True)
        threading.Thread(target=self.skeleton_worker, args=(image.copy(), skeleton_id), daemon=True).start()

    def skeleton_worker(self, image, skeleton_id):
        try:
            skeleton = extract_skeleton(image)
            with self.skeleton_lock:
                if skeleton_id != self.skeleton_id:
                    return
                self.skeleton_image = skeleton
            self.root.after(0, lambda: self.skeleton_ready(skeleton, skeleton_id))
            print(f"[SKELETON] OpenPose skeleton preview ready at {skeleton.width}x{skeleton.height}.", flush=True)
        except Exception:
            log_error("SKELETON PREVIEW ERROR")
            self.root.after(0, lambda: self.skeleton_failed(skeleton_id))
        finally:
            clear_memory()

    def skeleton_ready(self, skeleton, skeleton_id):
        if skeleton_id != self.skeleton_id:
            return
        self.extracting = False
        self.set_card("skeleton", skeleton)
        self.refresh()
        self.status("Pose detected. Step 2: press Edit Skeleton.")

    def skeleton_failed(self, skeleton_id):
        if skeleton_id != self.skeleton_id:
            return
        self.extracting = False
        self.set_card("skeleton", None, "Could not detect a pose. Try another photo.")
        self.refresh()
        self.status("Pose detection failed.")

    def open_skeleton_editor(self):
        if self.skeleton_image is None or self.source_image is None:
            messagebox.showwarning("Skeleton Not Ready", "Please wait until the skeleton preview is ready.")
            return
        self.editor_window = SkeletonEditor(self.root, self.source_image.copy(), None, self.apply_edited_skeleton, self.editor_closed)
        self.editor_window.transient(self.root)
        self.editor_window.grab_set()
        self.editor_window.focus_force()
        self.refresh()
        self.status("Editing skeleton...")

    def apply_edited_skeleton(self, pose_data):
        try:
            validate_pose(pose_data)
            size = (int(pose_data["image_width"]), int(pose_data["image_height"]))
            rendered = render_pose(pose_data, size, pose_hands(pose_data, size))
            with self.skeleton_lock:
                self.skeleton_pose_data = copy_json(pose_data)
                self.skeleton_image = rendered
            self.set_card("skeleton", rendered)
            self.refresh()
            self.status("New pose applied. Step 3: press Generate.")
            print(f"[SKELETON] JSON skeleton applied with {len(pose_data['joints'])} joints.", flush=True)
        except Exception as error:
            traceback.print_exc()
            messagebox.showerror("Skeleton JSON Error", str(error))

    def editor_closed(self):
        self.editor_window = None
        self.refresh()
        if self.skeleton_pose_data is None:
            self.status("Editor closed. Press Apply in the editor to use the new pose.")

    def start_processing(self):
        if self.source_image is None:
            messagebox.showwarning("Missing Source", "Please upload the source person image.")
            return
        with self.skeleton_lock:
            pose_data = copy_json(self.skeleton_pose_data) if self.skeleton_pose_data is not None else None
        if pose_data is None:
            messagebox.showwarning("Skeleton Not Ready", "Please open Edit Skeleton and press Apply Skeleton first.")
            return
        if not torch.cuda.is_available():
            messagebox.showerror("CUDA Error", "CUDA was not detected.")
            return
        try:
            config = self.read_config_editor(save=True)
        except Exception as error:
            self.config_error(error)
            return

        files = [config["checkpoint_path"]] + config["negative_embeddings"] + [lora["path"] for lora in config["loras"]]
        missing = [path for path in files if not os.path.isfile(path)]
        if missing:
            messagebox.showerror("File Not Found", "These files were not found:\n\n" + "\n".join(missing))
            return

        embeddings = ", ".join(os.path.basename(path) for path in config["negative_embeddings"]) or "none"
        loras = ", ".join(f"{os.path.basename(lora['path'])} @ {lora.get('weight', 1.0)}" for lora in config["loras"]) or "none"
        log(
            f"[GENERATION] JSON skeleton size: {pose_data['image_width']}x{pose_data['image_height']}",
            f"[GENERATION] JSON joints: {len(pose_data['joints'])}",
            f"[GENERATION] Configuration: {self.config_path}",
            f"[GENERATION] Checkpoint: {config['checkpoint_path']}",
            f"[GENERATION] Negative embeddings: {embeddings}",
            f"[GENERATION] LoRAs: {loras}",
        )
        chain_config = None
        if self.chain_var.get():
            chain_config = str(chain_bridge.resolve_config(self.chain_config_path()))
            if not os.path.isfile(chain_config):
                messagebox.showerror("DiffuVision Config Not Found", f"Turn off 'Send result to DiffuVision' or fix \"chain_config\":\n\n{chain_config}")
                return
            print(f"[CHAIN] After generation the result goes to DiffuVision with {chain_config}", flush=True)
        self.generating = True
        self.set_card("result", None, "Generating...")
        self.refresh()
        self.status("Starting generation...")
        threading.Thread(target=self.generation_worker, args=(config, pose_data, chain_config), daemon=True).start()

    def generation_worker(self, config, pose_data, chain_config=None):
        result = None
        try:
            if chain_config:
                # 4 GB VRAM: make the running DiffuVision park its SD model in RAM before loading ours.
                self.status("Freeing VRAM in DiffuVision...")
                if not chain_bridge.offload_app(self.status):
                    raise RuntimeError("DiffuVision stayed busy, so its VRAM could not be freed.")
            result = self.generate(config, pose_data)
            self.root.after(0, lambda: self.show_result(result))
            if not chain_config:
                log("", SEP, "GENERATION COMPLETE", "Result kept in memory only.", "No automatic output file was created.", SEP, "")
        except Exception:
            log_error("GENERATION ERROR")
            self.root.after(0, self.generation_failed)
        finally:
            clear_memory()
            if chain_config:
                chain_bridge.trim_memory()
        if result is None and chain_config:
            chain_bridge.send({"cmd": "restore"})
        if result is not None and chain_config:
            self.send_to_app(result, chain_config)

    def send_to_app(self, result, chain_config):
        try:
            path, control_path = chain_bridge.save_result(result, self.source_path, getattr(self, "chain_skeleton", None))
            mode = chain_bridge.run_in_app(path, chain_config, control_path)
            log("", SEP, "GENERATION COMPLETE", f"Pose result saved: {path}",
                "Sent to the open DiffuVision window." if mode == "sent" else "Starting DiffuVision (app.py)... it generates as soon as its model loads.", SEP, "")
            self.status("Sent to DiffuVision: it is generating now." if mode == "sent" else "Starting DiffuVision to finish the image...")
        except Exception:
            log_error("CHAIN ERROR")
            self.status("Could not send the result to DiffuVision. See the Console tab.")

    def generate(self, config, pose_data):
        clear_memory()
        self.status("Step 1/9: Preparing image...")
        print("[1/9] Preparing source image...", flush=True)
        with Image.open(self.source_path) as file:
            source_raw = self.filter_sd_image(file)
        width, height = work_size(source_raw)
        source_img = source_raw.convert("RGB").resize((width, height), LANCZOS)
        print(f"[1/9] Source image prepared at {width}x{height}.", flush=True)

        self.status("Step 2/9: Finding the person and background...")
        person_mask = segment_person(source_img)
        source_points, source_details = detect_source_pose(source_img)
        details = move_details(source_details, source_points, pose_points(pose_data, (width, height)))
        details.update(pose_hands(pose_data, (width, height)))
        skeleton_img = render_pose(pose_data, (width, height), details).convert("RGB")
        self.chain_skeleton = skeleton_img
        self.root.after(0, lambda image=skeleton_img: self.show_controlnet_pose(image))
        print(f"[2/9] ControlNet pose rendered with {', '.join(sorted(details)) or 'no'} hand/face detail.", flush=True)
        erase_mask, inpaint_mask, blend_mask, repaint_face = build_inpaint_masks(person_mask, pose_data, source_points, config, source_details)
        person_crop = crop_person(source_img, person_mask)
        if erase_mask is not None:
            source_img = erase_background(source_img, erase_mask, person_mask)
            print("[2/9] Old limbs erased to background.", flush=True)
        percent = np.count_nonzero(np.asarray(inpaint_mask) > 127) * 100 / (width * height)
        print(f"[2/9] Person mask ready. Repainting {percent:.1f}% of the image, the rest is kept.", flush=True)

        self.status("Step 3/9: Finding the face...")
        face_crop = source_face_crop(source_raw)
        references = [person_crop]
        scales = [float(config["identity_strength"])]
        if face_crop is not None:
            references.append(face_crop)
            scales.append(float(config["face_identity_strength"]))
            print("[3/9] Source face found for the face IP-Adapter.", flush=True)
        else:
            print("[3/9] No source face found. Using the body IP-Adapter only.", flush=True)

        self.status("Steps 4-7/9: Loading models and drawing the new pose...")
        body_result = generate_body(config, source_img, inpaint_mask, skeleton_img, references, scales)
        clear_memory()
        print("[7/9] Body generation complete.", flush=True)

        if repaint_face:
            self.status("Step 8/9: Fixing the face...")
            try:
                body_result = refine_face(body_result, source_raw, config)
                print("[8/9] Face refinement complete.", flush=True)
            except Exception:
                log_error("FACE REFINEMENT ERROR")
                print("Keeping the original body result.", flush=True)
                clear_memory()
        else:
            print("[8/9] Head did not move. Original face kept, face refinement skipped.", flush=True)

        self.status("Step 9/9: Upscaling and pasting into the full-resolution photo...")
        full_img = load_full_image(self.source_path)
        final = finish_full_resolution(full_img, source_img, erase_mask, body_result.convert("RGB"), blend_mask)
        print(f"[9/9] Result pasted into the original photo at {final.width}x{final.height}.", flush=True)
        if final.width > width * 1.3:
            self.status("Step 9/9: Adding detail at full resolution...")
            final = refine_details(config, final, blend_mask)
            print("[9/9] Full-resolution detail pass complete.", flush=True)
        self.status("Step 9/9: Redrawing hands and feet up close...")
        final = refine_parts(config, final, pose_data, details, (width, height), blend_mask)
        return final

    def show_controlnet_pose(self, image):
        with self.skeleton_lock:
            self.skeleton_image = image
        self.set_card("skeleton", image)

    def show_result(self, result):
        self.result_image = result
        self.generating = False
        self.set_card("result", result)
        self.refresh()
        self.status("Done! Save the comparison or try another pose.")

    def generation_failed(self):
        self.generating = False
        self.set_card("result", None, "Generation failed. Check the Console tab.")
        self.refresh()
        self.status("Generation failed. See the Console tab for details.")

    def save_comparison_image(self):
        if self.source_image is None or self.skeleton_image is None or self.result_image is None:
            messagebox.showwarning("Comparison Not Ready", "Please generate an output image before saving the comparison.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Files", "*.png"), ("JPEG Files", "*.jpg *.jpeg")])
        if not path:
            return
        try:
            images = [("Original", self.source_image), ("OpenPose Skeleton", self.skeleton_image), ("Output", self.result_image)]
            build_comparison(images).save(path)
            self.status(f"Saved: {os.path.basename(path)}")
            print(f"[COMPARISON] Saved comparison image: {path}", flush=True)
        except Exception as error:
            traceback.print_exc()
            messagebox.showerror("Comparison Save Error", str(error))


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    PoseChangerApp(root)
    root.mainloop()
