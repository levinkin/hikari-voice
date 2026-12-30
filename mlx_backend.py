import gc
import re
import types
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_audio.tts.generate import load_audio
from mlx_audio.tts.models.omnivoice.duration import RuleDurationEstimator
from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt
from mlx_audio.tts.utils import load_model


emotions_dir = Path(__file__).parent / "emotions"
emotions = []
emotion_strength = 0.3

EMOTION_ALIASES = {
    "calm": "neutral",
    "relaxed": "warm",
    "callout": "happy",
    "angry": "doubtful",
    "pouting": "doubtful",
    "bashful": "shy",
    "embarrassed": "shy",
    "tease": "flustered",
    "intimate": "flustered",
    "tender": "warm",
    "loving": "warm",
    "cozy": "sleepy",
    "startled": "surprised",
    "pain": "surprised",
    "shocked": "surprised",
    "crying": "sad",
}

OMNI_TAG_RE = re.compile(
    r"\[(laughter|sigh|confirmation-en|question-en|question-ah|question-oh|"
    r"question-ei|question-yi|surprise-ah|surprise-oh|surprise-wa|"
    r"surprise-yo|dissatisfaction-hnn)\]"
)
LAUGH_PREFIX_RE = re.compile(r"^\s*(?:he(?:he)+|ha(?:ha)+)[,!.~…\s]*", re.IGNORECASE)
duration_estimator = RuleDurationEstimator()


@dataclass(frozen=True)
class OmniProfile:
    reference: str | None
    pace: float = 1.0
    guidance: float = 2.0
    temperature: float = 0.0
    instruct: str = "None"


gentle_reference = "sad"
omni_profiles = {
    None: OmniProfile(None),
    "happy": OmniProfile("laughing", 1.03, temperature=0.25),
    "laughing": OmniProfile("laughing", temperature=0.25),
    "surprised": OmniProfile("flustered", 1.0, 1.6),
    "startled": OmniProfile("doubtful", 1.0, 1.6),
    "pain": OmniProfile("flustered", temperature=0.25),
    "flustered": OmniProfile("flustered", 1.12, 2.5),
    "embarrassed": OmniProfile("flustered", 1.08, temperature=0.25),
    "shy": OmniProfile(gentle_reference, 1.06, temperature=0.25),
    "bashful": OmniProfile("flustered", 1.08),
    "tease": OmniProfile("laughing", 1.02),
    "warm": OmniProfile(gentle_reference, 1.03),
    "tender": OmniProfile(gentle_reference, 1.10),
    "loving": OmniProfile(gentle_reference, 1.11, 2.5),
    "intimate": OmniProfile(gentle_reference, 1.14, temperature=0.25),
    "whisper": OmniProfile(gentle_reference, 1.12, instruct="whisper"),
    "sad": OmniProfile("doubtful", 1.12, temperature=0.25),
    "doubtful": OmniProfile("doubtful", 1.07, temperature=0.25),
    "angry": OmniProfile("flustered", 1.04, temperature=0.25),
    "neutral": OmniProfile("happy"),
    "calm": OmniProfile("happy", 1.08),
    "relaxed": OmniProfile("happy", 1.06, temperature=0.25),
    "callout": OmniProfile("laughing", 1.02, 1.6),
}


class DiskEmbedding(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table

    def __call__(self, token_ids):
        ids = np.array(token_ids)
        rows = mx.array(self.table[ids.reshape(-1)]).view(mx.bfloat16)
        return rows.reshape(*ids.shape, self.table.shape[1])


def cached_speaker_embedding(self, audio, sr=24000):
    if self.emotion not in self.speaker_embeddings:
        self.speaker_embeddings[self.emotion] = self.original_speaker_embedding(audio, sr)
        mx.eval(self.speaker_embeddings[self.emotion])
    return self.speaker_embeddings[self.emotion]


def cached_inputs(self, text, ref_audio, ref_text, language="auto"):
    prefix, reference, suffix, pad, codes = self.prompts[self.emotion]
    chat = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    ids = mx.array(self.tokenizer.encode(chat)[3:-5], dtype=mx.int32)[None, :]
    embeddings = self.talker.get_text_embeddings()(ids)
    combined = mx.concatenate([reference, embeddings], axis=1)
    target = self.talker.text_projection(combined) + self.codec_pad
    return mx.concatenate([prefix, target, suffix], axis=1), pad, pad, codes


class DecoderPrimer:
    def __init__(self, decoder, codes):
        decoder.reset_streaming_state()
        mx.eval(decoder.streaming_step(codes[:, :, -25:]))
        self.layers = []
        for layer in decoder._transformer_cache:
            state = tuple(mx.contiguous(x) for x in layer.state)
            self.layers.append((type(layer), state, layer.meta_state))
        self.buffers = []
        for _, module in decoder.named_modules():
            for key in ("_buffer", "_overflow"):
                value = getattr(module, key, None)
                if value is not None:
                    tail = mx.take(value, mx.array([0]), axis=0)
                    self.buffers.append((module, key, tail))
        mx.eval([state for _, state, _ in self.layers], [tail for _, _, tail in self.buffers])
        decoder.reset_streaming_state()

    def restore(self, decoder):
        decoder._transformer_cache = [cls.from_state(state, meta) for cls, state, meta in self.layers]
        for module, key, tail in self.buffers:
            setattr(module, key, tail)


def primed_step(self, codes):
    if self._transformer_cache is None:
        self.primer.restore(self)
    return self.original_step(codes)


def cache_prompt(model, mood, audio, transcript):
    model.emotion = mood
    prompt, _, pad, codes = model._prepare_icl_generation_inputs("", audio, transcript)
    chat = f"<|im_start|>assistant\n{transcript}<|im_end|>\n"
    ids = mx.array(model.tokenizer.encode(chat)[3:-2], dtype=mx.int32)[None, :]
    reference = model.talker.get_text_embeddings()(ids)
    split = prompt.shape[1] - codes.shape[2] - 2
    prefix = prompt[:, :split - ids.shape[1]]
    model.prompts[mood] = (prefix, reference, prompt[:, split:], pad, codes)
    mx.eval(model.prompts[mood])


def style_omni_text(text, emotion):
    text = text.strip()
    if text and text[-1].isalnum():
        text += "."
    if OMNI_TAG_RE.search(text):
        return text
    rest = LAUGH_PREFIX_RE.sub("", text, count=1).strip()
    if rest and rest != text:
        return f"[laughter] {rest}"
    if emotion == "laughing" and text.endswith("!"):
        return f"{text} [laughter]"
    if emotion in ("surprised", "startled") and re.match(r"^(really|how|you did)\b", text, re.I):
        return f"[surprise-oh] {text}"
    if emotion == "doubtful" and re.match(r"^(are you|really|is that)\b", text, re.I):
        return f"[question-oh] {text}"
    if emotion == "angry" and re.match(r"^(hey|no)\b", text, re.I):
        return f"[dissatisfaction-hnn] {text}"
    if emotion in ("shy", "bashful", "flustered", "embarrassed"):
        return re.sub(r"^(i was hoping|i thought|well|wait|hey|please|but),?\s+", r"\1... ", text, flags=re.I)
    if emotion in ("intimate", "loving", "whisper", "sad"):
        return text.replace(", ", "... ", 1)
    if emotion == "happy" and text.count("!") > 1:
        return text.replace("!", ".", 1)
    return text


def omni_duration(text, profile):
    spoken = OMNI_TAG_RE.sub(" ", text).strip()
    tokens = duration_estimator.estimate_duration(spoken, "Nice to meet you.", 25)
    seconds = max(tokens * 1.15 / 25, len(spoken.split()) * 0.31)
    for tag in OMNI_TAG_RE.findall(text):
        seconds += 0.65 if tag in ("sigh", "laughter") else 0.42
    return max(0.4, seconds * profile.pace + 0.20)


def finish_omni_audio(audio):
    peak = np.max(np.abs(audio))
    if peak > 0.97:
        audio = audio * (0.97 / peak)
    power = np.mean(audio.reshape(-1, 240) ** 2, axis=1)
    active = np.flatnonzero(power > max(1e-6, power.max() * 10 ** (-38 / 10)))
    if active.size:
        end = (active[-1] + 1) * 240
        audio = audio[:end + 5520].copy()
        audio[-120:] *= np.linspace(1, 0, 120)
        if len(audio) < end + 2400:
            audio = np.pad(audio, (0, end + 2400 - len(audio)))
    return audio


def load(model_name, voice_path, reference_text, temperature, steps=20):
    mx.set_cache_limit(0)
    model = load_model(model_name)
    emotions.clear()
    if "omnivoice" in model_name.lower():
        model.backend_kind = "omnivoice"
        model.num_steps = steps
        model.ref_prompts = {}
        default_tokens = create_voice_clone_prompt(str(voice_path), tokenizer=model.audio_tokenizer, max_duration_s=9.5)
        mx.eval(default_tokens)
        model.ref_prompts[None] = (default_tokens, reference_text)
        for path in sorted(emotions_dir.glob("*.wav")):
            transcript_path = path.with_suffix(".txt")
            if not transcript_path.exists():
                continue
            tokens = create_voice_clone_prompt(str(path), tokenizer=model.audio_tokenizer, max_duration_s=9.5)
            mx.eval(tokens)
            model.ref_prompts[path.stem] = (tokens, transcript_path.read_text().strip())
            emotions.append(path.stem)
        for alias, profile in omni_profiles.items():
            if alias and alias not in emotions and profile.reference in model.ref_prompts:
                emotions.append(alias)
        gc.collect()
        mx.clear_cache()
        mx.set_cache_limit(128 * 1024 * 1024)
        list(speak(model, "Hey.", None, temperature, None))
        return model

    table_path = Path(__file__).parent / f"text_table-{quote(model_name, safe='')}.u16"
    model.backend_kind = "qwen"
    reference_audio = load_audio(str(voice_path), sample_rate=model.sample_rate)
    references = {None: (reference_audio, reference_text)}
    for path in sorted(emotions_dir.glob("*.wav")):
        transcript_path = path.with_suffix(".txt")
        if not transcript_path.exists():
            continue
        references[path.stem] = (load_audio(str(path), sample_rate=model.sample_rate), transcript_path.read_text().strip())
        emotions.append(path.stem)
    model.speaker_embeddings = {}
    model.original_speaker_embedding = model.extract_speaker_embedding
    model.extract_speaker_embedding = types.MethodType(cached_speaker_embedding, model)
    text_weight = model.talker.model.text_embedding.weight
    if not table_path.exists():
        np.array(text_weight.view(mx.uint16)).tofile(table_path)
    model.talker.model.text_embedding = DiskEmbedding(np.memmap(table_path, dtype=np.uint16, mode="r", shape=text_weight.shape))
    del text_weight
    codec_pad_id = model.config.talker_config.codec_pad_id
    model.codec_pad = model.talker.get_input_embeddings()(mx.array([[codec_pad_id]]))
    mx.eval(model.codec_pad)
    model.prompts = {}
    for mood, (audio, transcript) in references.items():
        cache_prompt(model, mood, audio, transcript)
    plain = model.speaker_embeddings[None]
    values = np.array(plain.astype(mx.float32)).reshape(-1)
    norm = np.linalg.norm(values)
    for path in sorted(emotions_dir.glob("*.bin")):
        if path.stem in references:
            continue
        direction = np.fromfile(path, dtype=np.float32)
        if direction.shape != values.shape:
            continue
        shifted = values + emotion_strength * norm * direction
        model.speaker_embeddings[path.stem] = mx.array(shifted * norm / np.linalg.norm(shifted)).reshape(plain.shape).astype(plain.dtype)
        mx.eval(model.speaker_embeddings[path.stem])
        emotions.append(path.stem)
        cache_prompt(model, path.stem, reference_audio, reference_text)
    for alias, target in EMOTION_ALIASES.items():
        if alias not in emotions and target in model.prompts:
            emotions.append(alias)
    model._prepare_icl_generation_inputs = types.MethodType(cached_inputs, model)
    model._icl_cache.clear()
    decoder = model.speech_tokenizer.decoder.streaming_step.__self__
    model.primers = {mood: DecoderPrimer(decoder, model.prompts[mood][-1]) for mood in references}
    decoder.original_step = decoder.streaming_step
    decoder.streaming_step = types.MethodType(primed_step, decoder)
    model.speech_tokenizer.encoder_model = types.SimpleNamespace()
    model.speaker_encoder = types.SimpleNamespace()
    gc.collect()
    mx.clear_cache()
    mx.set_cache_limit(4 * 1024 * 1024 * 1024)
    list(speak(model, "Hello there.", None, temperature, None))
    return model


def speak(model, text, seed, temperature, emotion):
    if getattr(model, "backend_kind", "qwen") == "omnivoice":
        profile = omni_profiles.get(emotion) or OmniProfile(emotion)
        ref_tokens, ref_text = model.ref_prompts.get(profile.reference, model.ref_prompts[None])
        if seed is not None:
            mx.random.seed(seed)
        styled = style_omni_text(text, emotion)
        duration = omni_duration(styled, profile)
        try:
            for budget in (duration, duration + 0.48):
                result = next(model.generate(
                    text=styled,
                    ref_tokens=ref_tokens,
                    ref_text=ref_text,
                    instruct=profile.instruct,
                    lang_code="en",
                    num_steps=model.num_steps,
                    guidance_scale=profile.guidance,
                    class_temperature=profile.temperature,
                    duration_s=budget,
                ))
                audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                if np.mean(audio[-240:] ** 2) < 0.0004:
                    break
            yield finish_omni_audio(audio)
        finally:
            mx.clear_cache()
        return

    if emotion not in model.prompts and emotion in EMOTION_ALIASES:
        emotion = EMOTION_ALIASES[emotion]
    model.emotion = emotion if emotion in model.prompts else None
    if model.emotion == "surprised":
        stripped = re.sub(r"^\s*ah+[,!.…\s]+", "", text, flags=re.IGNORECASE).strip()
        if stripped:
            text = stripped
    decoder = model.speech_tokenizer.decoder.streaming_step.__self__
    decoder.primer = model.primers.get(model.emotion, model.primers[None])
    if seed is not None:
        mx.random.seed(seed)
    options = model._resolve_generation_options(temperature, None, None, None, 1.2)
    try:
        for result in model._generate_icl(
            text=text, ref_audio=None, ref_text=None, stream=True,
            streaming_interval=0.5, streaming_context_size=0, **options,
        ):
            yield np.array(result.audio)
    finally:
        if decoder._transformer_cache is not None:
            decoder.reset_streaming_state()
        mx.clear_cache()
