# Telapak AI

A web app that registers a person's palm through a webcam and recognizes them when they scan it again.

## How it works

1. **MediaPipe** finds the hand (21 points) and checks that the fingers are open and the palm faces the camera.
2. The center of the palm is cut into a 128×128 grayscale image (the ROI).
3. **Otsu** extracts the palm lines (shown on the result page).
4. **ResNet50** turns the ROI into 2,048 numbers (an embedding).
5. **Register** saves 8 embeddings per hand. **Scan** compares a new embedding with the saved hands of
   the same side (right with right, left with left) using cosine distance. Photos are never stored.

## Dataset and models

The models are trained on [11k Hands](https://sites.google.com/view/11khands) (Afifi, 2019): palm
photos labeled with the person and the hand side. 106 people × 2 hands = **212 classes**, 3,469 palm
images, split 70/15/15 by capture order.

| Model               | Input           | Test accuracy | Training time | Size   |
| ------------------- | --------------- | ------------- | ------------- | ------ |
| **ResNet50** (used) | grayscale ROI   | **93.4%**     | 7.5 min       | 96 MB  |
| ResNet50            | Otsu palm lines | 86.5%         | 7.0 min       | 96 MB  |
| VGG16               | grayscale ROI   | 89.0%         | 25.4 min      | 540 MB |

The app uses ResNet50 without its last (class) layer, so new people can register without retraining.
Matching on the test set: EER 4.4%, threshold 0.42 picked on the validation set (the app uses 0.45 for
webcam photos). Details are in [hasil/](hasil/).

## Project structure

```
backend/    Flask API (Python); model.py loads the trained model
frontend/   React + Vite + Tailwind web app
training/   dataset preparation, training, and evaluation scripts
hasil/      training and matching results
data/       datasets (not in git)
model/      trained models (not in git)
```

## Run it

Requirements: Python 3.10, Node.js 20+, MySQL 8 (Laragon), an NVIDIA GPU for training.

```bash
# Setup
python -m venv .venv
.venv\Scripts\python -m pip install -r backend\requirements.txt

# Train (once): download 11k Hands into data/11k (HandInfo.csv + Hands/), then
.venv\Scripts\python training\siapkan_dataset.py     # cut palms into data/dataset/<id>_<side>/
.venv\Scripts\python training\bagi_dataset.py        # split into data/split/{latih,validasi,uji}
.venv\Scripts\python training\latih.py --model resnet50
.venv\Scripts\python training\latih.py --model vgg16
.venv\Scripts\python training\uji_pencocokan.py      # matching accuracy and threshold

# Backend: http://127.0.0.1:5000
cd backend
copy .env.example .env
..\.venv\Scripts\python app.py

# Frontend: http://localhost:5173 (in a second terminal)
cd frontend
npm install
npm run dev
```

## API docs

With the backend running, open **http://127.0.0.1:5000/api/docs**. The spec is in
[backend/openapi.yaml](backend/openapi.yaml).

## Tests and formatting

```bash
cd backend && ..\.venv\Scripts\python -m pytest -q        # backend tests
..\.venv\Scripts\python -m black backend training         # format Python (Black), from the project root
cd frontend && npm test                                   # frontend tests
cd frontend && npm run format                             # format JS, CSS, YAML, Markdown (Prettier)
```
