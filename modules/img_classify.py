import urllib.request
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoModelForImageClassification, CLIPModel, CLIPProcessor
from utils.image_loader import load_image
from utils.model_utils import load_hf_model
REAL = 'photorealistic'
ANIME = 'anime'
THREE_D = '3d'
CARTOON = 'cartoon'
CLASS_NAMES = [REAL, ANIME, THREE_D, CARTOON]
image = ['NONE', *CLASS_NAMES]
MALE = 'male'
FEMALE = 'female'
gender = ['NONE', MALE, FEMALE]
GENDER_NAMES = [MALE, FEMALE]
IMAGE_PROMPT = f'{REAL}, {ANIME}, {CARTOON}, or {THREE_D} image'
GENDER_TERMS = [['boy', 'man', 'male character'], ['girl', 'woman', 'female character']]
GENDER_TEMPLATES = [f'a {IMAGE_PROMPT} of a {{term}}', 'a portrait of a {term}', 'the face of a {term}']
GENDER_PROMPTS = [[template.format(term=term) for template in GENDER_TEMPLATES for term in terms] for terms in GENDER_TERMS]
CHILD = 'child'
TEEN = 'teenager'
YOUTH = 'young adult'
ADULT = 'adult'
MIDLIFE = 'middle-aged'
OLD = 'elderly'
age = [CHILD, TEEN, YOUTH, ADULT, MIDLIFE, OLD]
AGE_TERMS = {CHILD: ['a child', 'a kid'], TEEN: ['a teenager', 'an adolescent'], YOUTH: ['a young adult', 'a person in their twenties'], ADULT: ['an adult', 'a person in their thirties'], MIDLIFE: ['a middle-aged adult', 'a person in their fifties'], OLD: ['an elderly person', 'an old person']}
AGE_TEMPLATES = [f'a {IMAGE_PROMPT} of {{term}}', 'a portrait of {term}', 'the face of {term}']
AGE_PROMPTS = [[template.format(term=term) for template in AGE_TEMPLATES for term in AGE_TERMS[age_name]] for age_name in age]
Fview = 'front view'
Tview = 'top view'
Bview = 'back view'
LSview = 'left side view'
RSview = 'right side view'
Uview = 'bottom view'
VIEW_LABELS = [Fview, Tview, Bview, LSview, RSview, Uview]
view = ['NONE', *VIEW_LABELS]
SIDE = 'side view'
VIEW_GROUPS = [Fview, Tview, Bview, SIDE, Uview]
SIDE_INDEX = VIEW_GROUPS.index(SIDE)
TOP_INDEX = VIEW_GROUPS.index(Tview)
BOTTOM_INDEX = VIEW_GROUPS.index(Uview)
VIEW_PHRASES = ['facing the camera', 'seen from a high angle looking down at the head and shoulders from above', 'seen from behind with their back to the camera', 'seen in profile from the side facing left with the nose and chin visible', 'seen in profile from the side facing right with the nose and chin visible', 'seen from a low angle looking up from below with the legs closest to the camera and the sky behind']
VIEW_SUBJECTS = ['person', 'character', 'object']
CLASS_PROMPTS = [['a photo', 'a real photograph taken with a camera', 'a photograph of a person', 'a fashion runway photo', 'an old photo', 'a street photo', 'a portrait photo'], ['anime style art', 'anime girl', 'anime boy', 'manga page', 'japanese anime illustration', 'anime screenshot', 'chibi anime character', 'anime character in armor', 'anime mecha robot', 'cel shaded anime character', 'anime key visual', 'full body anime character'], ['3d render', '3d animated film still', '3d character render', 'cgi animation', 'video game screenshot with 3d graphics', 'blender render', 'unreal engine character'], ['western animated tv show', 'cartoon character', 'flat 2d cartoon', 'american cartoon still', 'comic book art', 'disney 2d animation still']]
# Added to the CLIP similarity of each class (same order as CLASS_NAMES): CLIP over-predicts drawn and 3d styles on real photos.
CLASS_BIAS = [0.0, -0.01, -0.01, -0.015]
VIEW_TEMPLATES = ['a {label} of a {s}', 'a photo of a {s} {phrase}', 'a {s} {phrase}', 'an orthographic {label} of a {s}']
MODEL_NAME = 'openai/clip-vit-base-patch16'
AGE_MODEL_NAME = 'dima806/fairface_age_image_detection'
AGE_MIDPOINTS = {'0-2': 1, '3-9': 6, '10-19': 15, '20-29': 25, '30-39': 35, '40-49': 45, '50-59': 55, '60-69': 65, 'more than 70': 77}
AGE_LIMITS = [13, 20, 30, 45, 65]
# Share of the FairFace age model; the rest is CLIP. FairFace alone is weaker on full scenes, CLIP alone on close-ups.
AGE_WEIGHT = 0.7
POSE_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task'
POSE_PATH = Path(__file__).resolve().parent / 'pose_landmarker_full.task'
# Signed shoulder width / torso length: about +0.6 facing the camera, +0.2 in profile, -0.6 from behind.
FRONT_MIN = 0.45
BACK_MAX = -0.2
VERTICAL_MIN = 0.6

def _short(error):
    return f'{type(error).__name__}: {str(error)[:300]}'

def _patch_protobuf():
    from google.protobuf import message_factory
    if not hasattr(message_factory.MessageFactory, 'GetPrototype'):
        message_factory.MessageFactory.GetPrototype = lambda self, descriptor: message_factory.GetMessageClass(descriptor)

def _load_pose():
    try:
        _patch_protobuf()
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not POSE_PATH.exists():
            urllib.request.urlretrieve(POSE_URL, POSE_PATH)
    except Exception as error:
        return None, None, _short(error)
    for source in ({'model_asset_path': str(POSE_PATH)}, {'model_asset_buffer': POSE_PATH.read_bytes()}):
        try:
            options = vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(**source), min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3)
            return mp, vision.PoseLandmarker.create_from_options(options), None
        except Exception as error:
            message = _short(error)
    return None, None, message

MP, POSE, POSE_ERROR = _load_pose()
print(f'[POSE] Pose landmarker: {"ready" if POSE else "unavailable - " + POSE_ERROR}')
VIEW_PROMPTS = [[template.format(label=label, phrase=phrase, s=subject) for template in VIEW_TEMPLATES for subject in VIEW_SUBJECTS] for label, phrase in zip(VIEW_LABELS, VIEW_PHRASES)]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[DEVICE] Using {device}')
print('[CLIP] Loading CLIP model...')
processor = load_hf_model(CLIPProcessor, MODEL_NAME, use_fast=False)
model = load_hf_model(CLIPModel, MODEL_NAME, torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32).to(device)
model.eval()

def _encode_text(prompts):
    inputs = processor(text=prompts, return_tensors='pt', padding=True).to(device)
    with torch.no_grad():
        return normalize(model.get_text_features(**inputs).float(), dim=-1)

def _encode_groups(groups):
    return torch.stack([normalize(_encode_text(prompts).mean(dim=0), dim=0) for prompts in groups])
CLASS_EMBEDDINGS = _encode_groups(CLASS_PROMPTS)
CLASS_OFFSET = torch.tensor(CLASS_BIAS, device=device)
GENDER_EMBEDDINGS = _encode_groups(GENDER_PROMPTS)
AGE_EMBEDDINGS = _encode_groups(AGE_PROMPTS)
VIEW_EMBEDDINGS = _encode_groups(VIEW_PROMPTS)
VIEW_GROUP_EMB = torch.cat([VIEW_EMBEDDINGS[:3], normalize(VIEW_EMBEDDINGS[3:5].mean(dim=0, keepdim=True), dim=-1), VIEW_EMBEDDINGS[5:]])

def _load_age():
    try:
        dtype = torch.float16 if device.type == 'cuda' else torch.float32
        age_processor = load_hf_model(AutoImageProcessor, AGE_MODEL_NAME, use_fast=False)
        age_model = load_hf_model(AutoModelForImageClassification, AGE_MODEL_NAME, torch_dtype=dtype).to(device).eval()
        years = [AGE_MIDPOINTS[age_model.config.id2label[index]] for index in range(len(AGE_MIDPOINTS))]
        return age_processor, age_model, np.searchsorted(AGE_LIMITS, years, side='right')
    except Exception as error:
        print(f'[AGE] Age model unavailable, using CLIP - {_short(error)}')
        return None, None, None

AGE_PROCESSOR, AGE_MODEL, AGE_GROUPS = _load_age()

PAD_COLOR = tuple(int(round(value * 255)) for value in processor.image_processor.image_mean)

def _square(picture):
    width, height = picture.size
    if width == height:
        return picture
    side = max(width, height)
    canvas = Image.new('RGB', (side, side), PAD_COLOR)
    canvas.paste(picture, ((side - width) // 2, (side - height) // 2))
    return canvas

def _rgb(source):
    if isinstance(source, Image.Image):
        return source.convert('RGB')
    return ImageOps.exif_transpose(load_image(source)).convert('RGB')

def _name(source):
    return 'image' if isinstance(source, Image.Image) else Path(source).name

def _image_features(pictures):
    pixels = processor(images=[_square(picture) for picture in pictures], return_tensors='pt')['pixel_values'].to(device, model.dtype)
    with torch.no_grad():
        return normalize(model.get_image_features(pixel_values=pixels).float(), dim=-1)

def _landmarks(picture):
    if POSE is None:
        return None
    result = POSE.detect(MP.Image(image_format=MP.ImageFormat.SRGB, data=np.ascontiguousarray(np.array(picture))))
    return result.pose_landmarks[0] if result.pose_landmarks else None

def _head_crop(picture):
    points = _landmarks(picture)
    if points is None:
        return None
    width, height = picture.size
    head = np.array([[point.x * width, point.y * height] for point in points[:11]])
    center = head.mean(axis=0)
    half = float(np.ptp(head, axis=0).max()) * 1.1
    if half < 16:
        return None
    return picture.crop((int(max(center[0] - half, 0)), int(max(center[1] - half * 1.2, 0)), int(min(center[0] + half, width)), int(min(center[1] + half * 0.8, height))))

def _picture(image_path, head=False):
    picture = _rgb(image_path)
    crop = _head_crop(picture) if head else None
    if head:
        print(f'[HEAD] Crop: {"used" if crop is not None else "not found, using full image"}')
    return picture if crop is None else crop

def _predict_scores(image_path, embeddings, head=False, offset=0.0):
    features = _image_features([_picture(image_path, head)])
    with torch.no_grad():
        return (model.logit_scale.exp() * (features @ embeddings.T + offset)).softmax(dim=-1).cpu().numpy()[0]

def _faces_right(image_path):
    picture = _rgb(image_path)
    scores = _image_features([picture, ImageOps.mirror(picture)]) @ VIEW_EMBEDDINGS[3:5].T
    difference = scores[:, 1] - scores[:, 0]
    return bool(difference[0] > difference[1])

def _pose_view(image_path):
    if POSE is None:
        print(f'[POSE] unavailable - {POSE_ERROR}')
        return None
    picture = _rgb(image_path)
    points = _landmarks(picture)
    if points is None:
        print('[POSE] no person found')
        return None
    width, height = picture.size
    xy = lambda index: np.array([points[index].x * width, points[index].y * height])
    torso = max(float(np.linalg.norm((xy(11) + xy(12) - xy(23) - xy(24)) / 2)), 1.0)
    turn = float(xy(11)[0] - xy(12)[0]) / torso
    faces_right = points[0].x > (points[7].x + points[8].x) / 2
    print(f'[POSE] signed shoulder/torso ratio {turn:.2f} (front > {FRONT_MIN}, back < {BACK_MAX}), faces {"right" if faces_right else "left"}')
    return (Fview if turn > FRONT_MIN else Bview if turn < BACK_MAX else SIDE), faces_right

def _print_scores(title, image_path, labels, probabilities):
    print(f'[{title}] {_name(image_path)}')
    for label, probability in sorted(zip(labels, probabilities), key=lambda item: item[1], reverse=True):
        print(f'  {label:<18} {probability * 100:6.2f}%')

def _predict(image_path, embeddings, title, labels, head=False):
    probabilities = _predict_scores(image_path, embeddings, head)
    _print_scores(title, image_path, labels, probabilities)
    index = int(probabilities.argmax())
    return index, float(probabilities[index]) * 100

def classify_image(file_path):
    probabilities = _predict_scores(file_path, CLASS_EMBEDDINGS, offset=CLASS_OFFSET)
    _print_scores('class', file_path, CLASS_NAMES, probabilities)
    results = {name: float(probability) for name, probability in zip(CLASS_NAMES, probabilities)}
    sorted_results = sorted(results.items(), key=lambda item: item[1], reverse=True)
    best_class, best_probability = sorted_results[0]
    return {'best_class': best_class, 'best_probability': best_probability, 'margin': best_probability - sorted_results[1][1], 'results': results, 'sorted_results': sorted_results, 'device': str(device)}

def predict_gender(image_path):
    index, confidence = _predict(image_path, GENDER_EMBEDDINGS, 'gender', GENDER_NAMES, True)
    return GENDER_NAMES[index], confidence

def _is_drawn(image_path):
    scores = _predict_scores(image_path, CLASS_EMBEDDINGS, offset=CLASS_OFFSET)
    return CLASS_NAMES[int(scores.argmax())] in (ANIME, CARTOON)

def predict_age(image_path):
    # The age model is trained on real faces, so drawings stay on CLIP only.
    if AGE_MODEL is None or _is_drawn(image_path):
        index, confidence = _predict(image_path, AGE_EMBEDDINGS, 'age', age, True)
        return age[index], confidence
    face = _picture(image_path, True)
    pixels = AGE_PROCESSOR(images=[face], return_tensors='pt')['pixel_values'].to(device, AGE_MODEL.dtype)
    with torch.no_grad():
        faces = AGE_MODEL(pixel_values=pixels).logits.float().softmax(dim=-1)[0].cpu().numpy()
    groups = np.bincount(AGE_GROUPS, weights=faces, minlength=len(age))
    scores = AGE_WEIGHT * np.log(groups + 1e-3) + (1 - AGE_WEIGHT) * np.log(_predict_scores(face, AGE_EMBEDDINGS) + 1e-3)
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    _print_scores('age', image_path, age, probabilities)
    index = int(probabilities.argmax())
    return age[index], float(probabilities[index]) * 100

def predict_view(image_path):
    probabilities = _predict_scores(image_path, VIEW_GROUP_EMB)
    _print_scores('view', image_path, VIEW_GROUPS, probabilities)
    index = int(probabilities.argmax())
    pose = _pose_view(image_path)
    # Pose geometry decides front/back/side; CLIP only overrides it for a confident top/bottom view.
    if pose and not (index in (TOP_INDEX, BOTTOM_INDEX) and probabilities[index] >= VERTICAL_MIN):
        index = VIEW_GROUPS.index(pose[0])
    name = VIEW_GROUPS[index]
    print(f'[GROUP] Final group: {name}')
    if name == SIDE:
        name = RSview if (pose[1] if pose else _faces_right(image_path)) else LSview
    return name, float(probabilities[index]) * 100
