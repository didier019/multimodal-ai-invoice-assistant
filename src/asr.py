from functools import lru_cache

@lru_cache(maxsize=1)
def model():
    from faster_whisper import WhisperModel
    return WhisperModel("small", device="cpu", compute_type="int8")

def transcribir(path):
    segments, _ = model().transcribe(str(path), language="es", beam_size=5, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments).strip()
