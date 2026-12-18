Project Demo

A short demonstration of the real-time voice clone detection system.



https://github.com/user-attachments/assets/9e300762-8a08-4fb5-9a8c-7e58dcf9950b


# AI-Powered Real-Time Voice Clone Detection

## About the Project

With the rise of AI-generated voices, it has become increasingly difficult to differentiate between real and cloned speech. We developed this project to detect potentially cloned voices in real time using machine learning.

The application takes live audio input, analyzes its acoustic features using a pre-trained ML model, and displays the detection result on a web interface.

This project was developed as part of Smart India Hackathon (SIH).

## Features

- Real-time voice clone detection
- Live microphone input
- Audio feature extraction and classification
- Real-time communication using WebSockets
- Web-based interface for displaying detection results

## How It Works

The audio captured through the microphone is sent to the backend using WebSockets. The backend processes the audio, extracts the required features, and passes them to the trained machine learning model.

The prediction is then sent back to the frontend, where the user can see the detection result in real time.

## Tech Stack

- Python
- FastAPI
- Scikit-learn
- WebSockets
- Joblib
- HTML, CSS and JavaScript

## Project Structure

```text
├── server.py
├── inference.py
├── generate_certs.py
├── environment.txt
├── models/
│   └── clone_detector.pkl
├── static/
└── README.md
```

## Model Training

The model was trained on an audio dataset using Kaggle. After training, the model was saved using Joblib as `clone_detector.pkl` and integrated into the backend for real-time predictions.

## Running the Project

Clone the repository:

```bash
git clone https://github.com/niya007-ui/AI-Powered-Real-Time-Detection-and-Prevention-of-Voice-Cloning-Impersonation-Attacks.git
```

Install the dependencies listed in `environment.txt`.

Start the server:

```bash
python server.py
```

Open the application using the URL displayed in the terminal.

## Future Improvements

- Improve detection accuracy in noisy environments.
- Train the model on a larger and more diverse dataset.
- Improve multilingual voice detection.
- Integrate the system with communication platforms.

## Note

The project is currently a prototype. Detection results may vary depending on audio quality and the voice cloning technique used.
