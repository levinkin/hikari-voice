import gc
import types
from pathlib import Path
from urllib.parse import quote

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_audio.tts.generate import load_audio
from mlx_audio.tts.utils import load_model


emotion_paths = sorted((Path(__file__).parent / "emotions").glob("*.bin"))
emotions = []
emotion_strength = 0.3


class DiskEmbedding(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table

    def __call__(self, token_ids):
        ids = np.array(token_ids)
        rows = mx.array(self.table[ids.reshape(-1)]).view(mx.bfloat16)
        return rows.reshape(*ids.shape, self.table.shape[1])


def cached_speaker_embedding(self, audio, sr=24000):
    if None not in self.speaker_embeddings:
        self.speaker_embeddings[None] = self.original_speaker_embedding(audio, sr)
        mx.eval(self.speaker_embeddings[None])
    return self.speaker_embeddings[self.emotion]


def load(model_name, voice_path, reference_text, temperature):
    table_path = Path(__file__).parent / f"text_table-{quote(model_name, safe='')}.u16"
    mx.set_cache_limit(0)
    model = load_model(model_name)
    reference_audio = load_audio(str(voice_path), sample_rate=model.sample_rate)
    model.speaker_embeddings = {}
    model.original_speaker_embedding = model.extract_speaker_embedding
    model.extract_speaker_embedding = types.MethodType(cached_speaker_embedding, model)
    text_weight = model.talker.model.text_embedding.weight
    if not table_path.exists():
        np.array(text_weight.view(mx.uint16)).tofile(table_path)
    model.talker.model.text_embedding = DiskEmbedding(np.memmap(table_path, dtype=np.uint16, mode="r", shape=text_weight.shape))
    del text_weight
    voice = (model, reference_audio, reference_text)
    list(speak(voice, "Hello there.", None, temperature, None))
    plain = model.speaker_embeddings[None]
    values = np.array(plain.astype(mx.float32)).reshape(-1)
    norm = np.linalg.norm(values)
    for path in emotion_paths:
        direction = np.fromfile(path, dtype=np.float32)
        if direction.shape != values.shape:
            continue
        shifted = values + emotion_strength * norm * direction
        model.speaker_embeddings[path.stem] = mx.array(shifted * norm / np.linalg.norm(shifted)).reshape(plain.shape).astype(plain.dtype)
        mx.eval(model.speaker_embeddings[path.stem])
        emotions.append(path.stem)
    model.speech_tokenizer.encoder_model = types.SimpleNamespace()
    model.speaker_encoder = types.SimpleNamespace()
    gc.collect()
    mx.clear_cache()
    return voice


def speak(voice, text, seed, temperature, emotion):
    model, reference_audio, reference_text = voice
    model.emotion = emotion
    if seed is not None:
        mx.random.seed(seed)
    options = model._resolve_generation_options(temperature, None, None, None, 1.2)
    for result in model._generate_icl(text=text, ref_audio=reference_audio, ref_text=reference_text, stream=True, streaming_interval=0.5, **options):
        yield np.array(result.audio)
