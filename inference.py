import io
import os
import sys
import logging
import numpy as np
import joblib

# Ensure compatibility with Python 3.13 where audioop was removed
try:
    import audioop_lts
    sys.modules['audioop'] = audioop_lts
    sys.modules['pyaudioop'] = audioop_lts
except ImportError:
    pass

logger = logging.getLogger("voice_detector.inference")
logging.basicConfig(level=logging.INFO)

# ==============================================================================
# Model Initialization
# ==============================================================================
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "clone_detector.pkl")


class CloneDetector:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.classes = [0, 1]
        self.n_features = 768
        self.device = "cpu"
        self.processor = None
        self.wav2vec_model = None
        self.load_model()

    def load_model(self):
        """Loads the pre-trained classifier model and Wav2Vec2 feature extractor once at startup."""
        if not os.path.exists(self.model_path):
            logger.error(f"[!] Model file not found at {self.model_path}")
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        try:
            self.model = joblib.load(self.model_path)
            if hasattr(self.model, "classes_"):
                self.classes = list(self.model.classes_)
            if hasattr(self.model, "n_features_in_"):
                self.n_features = int(self.model.n_features_in_)
            logger.info(
                f"[+] Clone detection classifier loaded from {self.model_path} "
                f"(classes: {self.classes}, expected features: {self.n_features})"
            )
        except Exception as e:
            logger.exception(f"[!] Failed to load model from {self.model_path}: {e}")
            raise

        # Load facebook/wav2vec2-base processor and feature extractor (matching sih.ipynb)
        try:
            import torch
            from transformers import Wav2Vec2Processor, Wav2Vec2Model

            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"

            logger.info(f"[+] Loading 'facebook/wav2vec2-base' feature extractor on device: {self.device}...")
            self.processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
            self.wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
            self.wav2vec_model.to(self.device)
            self.wav2vec_model.eval()
            logger.info("[+] 'facebook/wav2vec2-base' loaded successfully!")
        except Exception as e:
            logger.warning(
                f"[!] Failed to load facebook/wav2vec2-base ({e}). "
                "Feature extraction will fallback if torch/transformers are not yet installed."
            )

    def extract_features(
        self,
        audio_data: np.ndarray | None = None,
        mp3_bytes: bytes | io.BytesIO | None = None,
        sample_rate: int = 16000
    ) -> np.ndarray:
        """
        Extracts 768-dimensional Wav2Vec 2.0 representations matching the exact pipeline
        from `sih.ipynb`:
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            outputs = model(**inputs)
            features = outputs.last_hidden_state.mean(dim=1).numpy()[0]
        """
        # If audio_data was not passed directly, load from mp3_bytes
        if audio_data is None:
            if mp3_bytes is not None:
                try:
                    import librosa
                    buf = io.BytesIO(mp3_bytes) if isinstance(mp3_bytes, (bytes, bytearray)) else mp3_bytes
                    audio_data, sr = librosa.load(buf, sr=16000)
                except Exception as e:
                    logger.warning(f"[!] Failed to decode MP3 with librosa ({e}), using pydub fallback")
                    try:
                        import pydub
                        raw_bytes = mp3_bytes if isinstance(mp3_bytes, (bytes, bytearray)) else mp3_bytes.getvalue()
                        seg = pydub.AudioSegment.from_file(io.BytesIO(raw_bytes), format="mp3")
                        seg = seg.set_channels(1).set_frame_rate(16000)
                        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
                        max_amp = float(1 << (seg.sample_width * 8 - 1))
                        audio_data = samples / max_amp if max_amp > 0 else samples
                    except Exception as e2:
                        logger.error(f"[!] All audio decode methods failed: {e2}")
                        return np.zeros((1, self.n_features), dtype=np.float32)
            else:
                return np.zeros((1, self.n_features), dtype=np.float32)

        if len(audio_data) == 0:
            return np.zeros((1, self.n_features), dtype=np.float32)

        # Ensure audio is float32 1D array
        if audio_data.ndim > 1:
            audio_data = audio_data.flatten()
        audio_data = audio_data.astype(np.float32)

        # Run exact Wav2Vec2 extraction if loaded
        if self.processor is not None and self.wav2vec_model is not None:
            try:
                import torch
                inputs = self.processor(audio_data, sampling_rate=16000, return_tensors="pt")
                input_values = inputs.input_values.to(self.device)
                with torch.no_grad():
                    outputs = self.wav2vec_model(input_values)
                features = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]
                return features.reshape(1, -1)
            except Exception as e:
                logger.exception(f"[!] Error running Wav2Vec2 extraction: {e}")

        # Fallback if transformers/torch is unavailable
        features = np.zeros(self.n_features, dtype=np.float32)
        features[0] = float(np.mean(audio_data))
        features[1] = float(np.std(audio_data))
        return features.reshape(1, -1)

    def predict_proba(
        self,
        audio_data: np.ndarray | None = None,
        mp3_bytes: bytes | io.BytesIO | None = None,
        sample_rate: int = 16000
    ) -> tuple[float, float]:
        """
        Runs feature extraction and model inference on a 4-second audio window.
        Supports both raw PCM audio arrays and in-memory MP3 bytes.

        Returns:
        --------
        (p_real, p_ai): tuple of floats in [0.0, 1.0]
            p_real: Confidence that the voice is genuine human.
            p_ai: Confidence that the voice is an AI clone / synthetic.
        """
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        features = self.extract_features(audio_data=audio_data, mp3_bytes=mp3_bytes, sample_rate=sample_rate)
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Check feature dimension compatibility
        if features.shape[1] != self.n_features:
            logger.warning(
                f"[!] Feature dimension mismatch: got {features.shape[1]}, "
                f"expected {self.n_features}. Padding or trimming to fit."
            )
            adjusted = np.zeros((1, self.n_features), dtype=np.float32)
            valid_len = min(features.shape[1], self.n_features)
            adjusted[0, :valid_len] = features[0, :valid_len]
            features = adjusted

        probabilities = self.model.predict_proba(features)[0]

        # Model classes mapping (assuming class 0 = Real, class 1 = AI / Clone)
        if len(probabilities) == 1:
            p_real = float(probabilities[0])
            p_ai = 1.0 - p_real
        elif len(self.classes) >= 2:
            p_real = float(probabilities[0])
            p_ai = float(probabilities[1])
        else:
            p_real = float(probabilities[0])
            p_ai = float(1.0 - p_real)

        # Normalize to ensure sum is 1.0
        total = p_real + p_ai
        if total > 0:
            p_real /= total
            p_ai /= total
        else:
            p_real, p_ai = 0.5, 0.5

        return p_real, p_ai


# Global detector instance loaded once at server startup
detector = CloneDetector()


def extract_features(
    audio_data: np.ndarray | None = None,
    mp3_bytes: bytes | io.BytesIO | None = None,
    sample_rate: int = 16000
) -> np.ndarray:
    """Convenience module-level function delegating to the detector instance."""
    return detector.extract_features(audio_data=audio_data, mp3_bytes=mp3_bytes, sample_rate=sample_rate)


def predict_clone(
    audio_data: np.ndarray | None = None,
    mp3_bytes: bytes | io.BytesIO | None = None,
    sample_rate: int = 16000
) -> tuple[float, float]:
    """Convenience module-level function for clone detection inference."""
    return detector.predict_proba(audio_data=audio_data, mp3_bytes=mp3_bytes, sample_rate=sample_rate)
