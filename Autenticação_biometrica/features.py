import os
import cv2
import numpy as np
from dataclasses import dataclass

# --- Carregamento robusto do cascade ---
_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_cascade = cv2.CascadeClassifier(_CASCADE_PATH)
if _cascade.empty():
    raise RuntimeError(f"Falha ao carregar cascade em {_CASCADE_PATH}")

# Tamanho mínimo seguro para evitar asserções internas do OpenCV
_MIN_SAFE = (30, 30)  # 24 também funciona, mas 30 é um patamar conservador

def _clamp_min_size(ms):
    if not ms or len(ms) != 2:
        return _MIN_SAFE
    w, h = int(ms[0]), int(ms[1])
    return (max(_MIN_SAFE[0], w), max(_MIN_SAFE[1], h))

def detect_faces(gray, min_size=(90, 90)):
    """
    Detecta faces na imagem em tons de cinza.
    Retorna lista de retângulos (x, y, w, h) ordenados por área desc.
    """
    # Validações de entrada
    if gray is None:
        return []
    if not isinstance(gray, np.ndarray) or gray.size == 0:
        return []
    if len(gray.shape) != 2:
        # Se vier BGR por engano, converte
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        # detectMultiScale espera uint8
        gray = gray.astype(np.uint8)

    ms = _clamp_min_size(min_size)

    # Se a imagem for menor do que o min_size em qualquer dimensão, não tenta detectar
    if gray.shape[1] < ms[0] or gray.shape[0] < ms[1]:
        return []

    # flags legado removido para maior compatibilidade
    faces = _cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=ms
    )
    if len(faces) == 0:
        return []
    faces = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)
    return faces

def preprocess_face(gray_roi, size=(200, 200)):
    """
    Redimensiona, aplica CLAHE e retorna uint8.
    """
    if gray_roi is None or gray_roi.size == 0:
        return None
    if len(gray_roi.shape) != 2:
        gray_roi = cv2.cvtColor(gray_roi, cv2.COLOR_BGR2GRAY)

    face = cv2.resize(gray_roi, size, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    face = clahe.apply(face)
    if face.dtype != np.uint8:
        face = np.clip(face, 0, 255).astype(np.uint8)
    return face

@dataclass
class PredictResult:
    label: int
    confidence: float

class FaceEngineBase:
    def train(self, images, labels):
        raise NotImplementedError
    def predict(self, face):
        raise NotImplementedError
    def is_ready(self):
        return False

class LBPHEngine(FaceEngineBase):
    def __init__(self, radius=1, neighbors=8, grid_x=8, grid_y=8):
        self.model = None
        self.ok = False
        # Requer opencv-contrib-python
        if hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create"):
            self.model = cv2.face.LBPHFaceRecognizer_create(
                radius=radius, neighbors=neighbors, grid_x=grid_x, grid_y=grid_y
            )
            self.ok = True

    def train(self, images, labels):
        if not self.ok:
            raise RuntimeError("OpenCV sem módulo 'face'. Instale: pip install opencv-contrib-python")
        if not images or not labels:
            raise RuntimeError("Sem dados para treino do LBPH.")
        # Garante imagens uint8 2D e tamanhos consistentes
        proc = []
        for img in images:
            if img is None or getattr(img, "size", 0) == 0:
                continue
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)
            # Normaliza para o mesmo tamanho do preprocess padrão
            img = cv2.resize(img, (200, 200), interpolation=cv2.INTER_CUBIC)
            proc.append(img)
        if not proc:
            raise RuntimeError("Imagens inválidas para treino do LBPH.")
        self.model.train(proc, np.array(labels, np.int32))

    def predict(self, face):
        if face is None or face.size == 0:
            return PredictResult(-1, float("inf"))
        if len(face.shape) == 3:
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        if face.dtype != np.uint8:
            face = face.astype(np.uint8)
        # Garante o mesmo tamanho do treino
        face = cv2.resize(face, (200, 200), interpolation=cv2.INTER_CUBIC)
        lid, conf = self.model.predict(face)
        return PredictResult(lid, float(conf))

    def is_ready(self):
        return self.ok

class SimpleKNNEngine(FaceEngineBase):
    """
    Fallback leve que NAO depende de cv2.face.
    Treina média por label e compara por L2 em vetor 64x64 (flatten).
    """
    def __init__(self, threshold=1800.0):
        self.means = {}
        self.threshold = float(threshold)

    def train(self, images, labels):
        if not images or not labels:
            self.means = {}
            return
        buckets = {}
        for img, lb in zip(images, labels):
            if img is None or getattr(img, "size", 0) == 0:
                continue
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            v = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
            buckets.setdefault(lb, []).append(v)
        self.means = {lb: np.mean(np.stack(vs), axis=0) for lb, vs in buckets.items() if len(vs) > 0}

    def predict(self, face):
        if face is None or getattr(face, "size", 0) == 0 or not self.means:
            return PredictResult(-1, float("inf"))
        if len(face.shape) == 3:
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        v = cv2.resize(face, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
        best_lb, best_d = -1, 1e18
        for lb, m in self.means.items():
            d = float(np.linalg.norm(v - m))
            if d < best_d:
                best_d, best_lb = d, lb
        return PredictResult(best_lb, best_d)

    def is_ready(self):
        return True

def crop_primary_face_bgr(frame, min_size=(90, 90)):
    """
    Recebe frame BGR, detecta a maior face e retorna a face pré-processada (200x200, CLAHE).
    Retorna None se não encontrar.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    if len(frame.shape) != 3:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray, min_size)
    if not faces:
        return None
    x, y, w, h = faces[0]
    roi = gray[y:y + h, x:x + w]
    return preprocess_face(roi)