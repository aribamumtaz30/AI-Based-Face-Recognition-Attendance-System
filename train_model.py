import os
import torch
import pickle
import numpy as np
from PIL import Image
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from facenet_pytorch import MTCNN, InceptionResnetV1

# Setup Device & Models
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, margin=0, keep_all=False, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Dataset folder path check (Handles nested 'dataset/dataset' automatically)
dataset_path = "dataset"
if os.path.exists(os.path.join(dataset_path, "dataset")):
    dataset_path = os.path.join(dataset_path, "dataset")

X, y = [], []

print(f"Training process starting using folder: '{dataset_path}'...")

if not os.path.exists(dataset_path):
    print(f"[ERROR] '{dataset_path}' folder nahi mila! Kripya dataset folder ka structure check karein.")
    exit()

for person_name in os.listdir(dataset_path):
    person_dir = os.path.join(dataset_path, person_name)
    
    # Check if it's actually a directory/folder
    if not os.path.isdir(person_dir):
        continue

    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)
        
        # Skip if sub-item is not a file
        if not os.path.isfile(img_path):
            continue

        try:
            img = Image.open(img_path).convert('RGB')
            face_tensor = mtcnn(img)

            if face_tensor is not None:
                face_tensor = face_tensor.unsqueeze(0).to(device)
                with torch.no_grad():
                    embedding = resnet(face_tensor).cpu().numpy().flatten()
                
                X.append(embedding)
                y.append(person_name)
                print(f"[LOADED] {person_name} -> {img_name}")
            else:
                print(f"[WARNING] No face detected in: {img_path}")
        except Exception as e:
            print(f"[ERROR] Could not process {img_path}: {e}")

if len(X) == 0:
    print("\n[ERROR] Dataset me koi faces extract nahi ho sake! Check karein ki images folders ke andar maujood hain.")
    exit()

X = np.array(X)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# SVM Model with probability support
clf = SVC(kernel='linear', probability=True)
clf.fit(X, y_encoded)

# Save Model & Encoder
model_data = {
    "classifier": clf,
    "label_encoder": label_encoder
}

with open("facenet_svm_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("\nModel trained successfully and saved as 'facenet_svm_model.pkl'!")