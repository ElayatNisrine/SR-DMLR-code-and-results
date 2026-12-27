"""STEP 22 (KDEF): FaceNet embeddings (InceptionResnetV1, VGGFace2) for the Karolinska Directed Emotional Faces.
Uses the 980 front-view images (angle code S) of the 70 KDEF persons, seven emotions, two sessions.
KDEF file names follow <session A/B><sex F/M><id 01-35><emotion AF/AN/DI/HA/NE/SA/SU><angle S/HL/HR/FL/FR>.JPG.
Face detected and aligned by MTCNN; if no face is detected, the whole image is resized (count reported).
Writes features/emotion_facenet.npz (X: 512-d embeddings, emotion, person, path) and
features/emotion_dupgroups.npy (person identifier of each image, used for every person-level split).
Expected input: raw/kdef/KDEF/<folder>/<file>.JPG  (as distributed in KDEF_and_AKDEF).
NOTE: rewritten for the 2026 revision; check that it reproduces the features used in the article
(same image order and embeddings) before relying on it."""
import glob, os, re, numpy as np, torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1, fixed_image_standardization
from torchvision import transforms

EMO = {"AF": "afraid", "AN": "angry", "DI": "disgusted", "HA": "happy", "NE": "neutral", "SA": "sad", "SU": "surprised"}
pat = re.compile(r"^([AB])([FM])(\d\d)(AF|AN|DI|HA|NE|SA|SU)S\.JPE?G$", re.I)
paths = sorted(p for p in glob.glob("raw/kdef/KDEF/*/*") if pat.match(os.path.basename(p)))
assert len(paths) == 980, f"expected 980 front-view images, found {len(paths)}"
mt = MTCNN(image_size=160, margin=20, post_process=True)
net = InceptionResnetV1(pretrained="vggface2").eval()
fallback = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(), fixed_image_standardization])
X, emo, person, miss = [], [], [], 0
for p in paths:
    m = pat.match(os.path.basename(p)); im = Image.open(p).convert("RGB"); face = mt(im)
    if face is None:
        face = fallback(im); miss += 1
    with torch.no_grad():
        X.append(net(face.unsqueeze(0))[0].numpy())
    emo.append(EMO[m.group(4).upper()]); person.append(m.group(2).upper() + m.group(3))
os.makedirs("features", exist_ok=True)
np.savez("features/emotion_facenet.npz", X=np.array(X), emotion=np.array(emo), person=np.array(person), path=np.array(paths))
np.save("features/emotion_dupgroups.npy", np.unique(np.array(person), return_inverse=True)[1])
print(f"{len(X)} images, {len(set(person))} persons, no face detected in {miss}")
