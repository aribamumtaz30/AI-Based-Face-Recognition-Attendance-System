import csv
import time
import pickle
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).resolve().parent
FIELDS = ['Name', 'Date', 'Time', 'Status']
ABSENCE_SECONDS = 2

class Attendance:
    def __init__(self, folder=BASE):
        self.folder = Path(folder)
        self.day = None
        self.states = {}
        self.missing = {}
        self.armed = set()
        self.seen = set()

    def update(self, names, now=None, tick=None):
        now = now or datetime.now()
        tick = time.monotonic() if tick is None else tick
        day = now.strftime('%Y-%m-%d')
        path = self.folder / f'Attendance_{day}.csv'
        if day != self.day:
            states = {}
            if path.exists() and path.stat().st_size:
                with path.open(newline='', encoding='utf-8-sig') as f:
                    reader = csv.DictReader(f)
                    if not set(FIELDS).issubset(reader.fieldnames or []):
                        raise ValueError('Invalid attendance CSV columns')
                    for row in reader:
                        if row['Date'] == day and row['Status'] in ('Present', 'Out'):
                            if states.get(row['Name'], {}).get('Status') != 'Out':
                                states[row['Name']] = row
            self.states = states
            self.day = day
            self.missing.clear(); self.armed.clear(); self.seen.clear()
        names = set(names)
        for name in self.seen - names:
            if self.states.get(name, {}).get('Status') == 'Present':
                start = self.missing.setdefault(name, tick)
                if tick - start >= ABSENCE_SECONDS:
                    self.armed.add(name)
        for name in sorted(names):
            start = self.missing.pop(name, None)
            if start is not None and tick - start >= ABSENCE_SECONDS:
                self.armed.add(name)
            old = self.states.get(name)
            status = 'Present' if old is None else ('Out' if old['Status'] == 'Present' and name in self.armed else None)
            if status:
                row = dict(Name=name, Date=day, Time=now.strftime('%H:%M:%S'), Status=status)
                try:
                    header = not path.exists() or path.stat().st_size == 0
                    with path.open('a', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=FIELDS)
                        if header: writer.writeheader()
                        writer.writerow(row)
                    self.states[name] = row
                    self.armed.discard(name)
                    print('[SAVED]', name, status, row['Time'])
                except OSError as exc:
                    print('[CSV ERROR]', exc)
            self.seen.add(name)
        return {name: self.states.get(name) for name in names}


def main():
    import cv2
    import torch
    import numpy as np
    from PIL import Image
    from facenet_pytorch import MTCNN, InceptionResnetV1
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    detector = MTCNN(image_size=160, margin=0, keep_all=True, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    with (BASE / 'facenet_svm_model.pkl').open('rb') as f:
        model = pickle.load(f)  # Only load your trusted local model.
    clf, encoder = model['classifier'], model['label_encoder']
    attendance = Attendance()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError('Cannot open webcam')
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            tick = time.monotonic()
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            boxes, probs = detector.detect(img)
            detections = []
            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob < 0.85: continue
                    faces = detector.extract(img, np.array([box]), save_path=None)
                    if faces is None or len(faces) == 0: continue
                    with torch.no_grad():
                        embedding = resnet(faces[0].unsqueeze(0).to(device)).cpu().numpy()
                    scores = clf.predict_proba(embedding)[0]
                    idx = int(np.argmax(scores))
                    name = str(encoder.inverse_transform([clf.classes_[idx]])[0]) if scores[idx] > 0.50 else None
                    detections.append((box, name))
            results = attendance.update([name for _, name in detections if name is not None], tick=tick)
            for box, name in detections:
                x1,y1,x2,y2 = map(int, box)
                x1,y1 = max(0,x1),max(0,y1)
                x2,y2 = min(frame.shape[1]-1,x2),min(frame.shape[0]-1,y2)
                color = (0,255,0) if name is not None else (0,0,255)
                row = results.get(name)
                label = f"{name} - {row['Status']}" if row else (name or 'Unknown')
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                cv2.putText(frame,label,(x1,max(20,y1-10)),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)
                if row:
                    cv2.putText(frame,f"{row['Date']} {row['Time']}",(x1,min(y2+25,frame.shape[0]-5)),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
            cv2.imshow('Face Recognition Attendance System',frame)
            if cv2.waitKey(1) & 0xff == ord('q'): break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
