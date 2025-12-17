# app_streamlit_clean_validated.py
# Minimal, cleaned app for local Legal Clause Generator.
# Loads tokenizer + encoder/decoder, builds inference decoder (best-effort),
# and runs validated generation with clear user errors (no verbose diagnostics).

import os
import pickle
import math
from typing import List, Any, Tuple, Optional
import re
import numpy as np
import streamlit as st
import traceback

# ---------------- CONFIG ----------------
MODEL_DIR = r"C:/Users/ACER.LAPTOP-VK2UQI7T/Downloads/legal_clause_generator/"
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "encoder_model.keras")
DECODER_PATH = os.path.join(MODEL_DIR, "decoder_model.keras")
SEQ2SEQ_PATH = os.path.join(MODEL_DIR, "seq2seq_model.keras")

# -------- Safe Tokenizer Loader --------
class SimpleTokenizer:
    def __init__(self):
        self.word_index = {}
        self.index_word = {}
        self.char_level = False
        self.lower = True
    def  self.__dict__.update(state):
    if not getattr(self, "index_word", {}):
            self.index_word = {v: k for k, v in self.word_index.items()}

    def texts_to_sequences(self, texts):
        out = []
        for text in texts:
            seq = []
            if self.char_level:
                for ch in text:
                    idx = self.word_index.get(ch) or self.word_index.get(ch.lower())
                    if idx:
                        seq.append(idx)
            else:
                for tok in text.split():
                    idx = self.word_index.get(tok) or self.word_index.get(tok.lower())
                    if idx is None:
                        # fallback to character-level matching for unknown token
                        for ch in tok:
                            i2 = self.word_index.get(ch) or self.word_index.get(ch.lower())
                            if i2:
                                seq.append(i2)
                    else:
                        seq.append(idx)
            out.append(seq)
        return out

class KerasTokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module.startswith("keras.src.legacy.preprocessing.text") and name == "Tokenizer") \
        or (module.startswith("keras_preprocessing.text") and name == "Tokenizer") \
        or (module == "keras.preprocessing.text" and name == "Tokenizer"):
            return SimpleTokenizer
        return super().find_class(module, name)

def load_tokenizer(path):
    with open(path, "rb") as f:
        return KerasTokenizerUnpickler(f).load()

# ------------------ Safety / Validation ------------------
PROFANITY = {"damn", "shit", "fuck", "bitch", "asshole", "bastard", "cunt", "motherfucker", "slut"}
ILLEGAL_TERMS = {"bomb", "explosive", "weapon", "kill", "murder", "terrorist"}
PII_PATTERNS = [
    re.compile(r"\b\d{12}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b\d{10}\b"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
]
LEGAL_KEYWORDS = {
    "agreement", "contract", "party", "parties", "confidential", "confidentiality",
    "terminate", "termination", "notice", "governing", "law", "jurisdiction",
    "liability", "indemnity", "indemnify", "warranty", "payment", "obligation",
    "breach", "damages", "services", "terms", "conditions", "scope", "deliverable",
    "representation", "covenant", "dispute", "resolution", "force majeure", "nda",
    "assignment", "intellectual", "property", "ownership", "conflict", "governed"
}

MIN_PROMPT_CHARS = 15
MIN_LEGAL_KEYWORD_RATIO = 0.15
MIN_LEGAL_KEYWORDS_PRESENT = 1

def contains_blacklisted_phrase(text: str) -> List[str]:
    found = []
    lower = text.lower()
    for w in PROFANITY | ILLEGAL_TERMS:
        if re.search(r"\b" + re.escape(w) + r"\b", lower):
            found.append(w)
    for pat in PII_PATTERNS:
        if pat.search(text):
            found.append(f"PII:{pat.pattern}")
    return found

_word_regex = re.compile(r"\w+['-]?\w*|\w+")

def analyze_relevance(text: str) -> Tuple[bool, float, List[str]]:
    words = _word_regex.findall(text.lower())
    if not words:
        return False, 0.0, []
    legal_hits = 0
    nonlegal = []
    for w in words:
        matched = False
        for kw in LEGAL_KEYWORDS:
            if kw in w:
                legal_hits += 1
                matched = True
                break
        if not matched:
            nonlegal.append(w)
    legal_ratio = legal_hits / len(words)
    is_relevant = (legal_hits >= MIN_LEGAL_KEYWORDS_PRESENT) and (legal_ratio >= MIN_LEGAL_KEYWORD_RATIO)
    nonlegal_samples = [w for w in nonlegal if any(c.isalpha() for c in w)][:6]
    return is_relevant, legal_ratio, nonlegal_samples

def is_mostly_nonalpha(text: str, threshold: float = 0.6) -> bool:
    tokens = _word_regex.findall(text)
    if not tokens:
        return True
    nonalpha_count = sum(1 for t in tokens if sum(c.isalpha() for c in t) / max(1, len(t)) < 0.5)
    return (nonalpha_count / len(tokens)) > threshold

# ---------------- UI ----------------
st.set_page_config(page_title="Legal Clause Generator", layout="centered")
st.title("📜 Legal Clause Generator")

# Load tokenizer (quiet)
try:
    tokenizer = load_tokenizer(TOKENIZER_PATH)
except Exception as e:
    st.error("Failed to load tokenizer.pkl — check MODEL_DIR path.")
    st.stop()

START_TOKEN = tokenizer.word_index.get("⟨")
END_TOKEN = tokenizer.word_index.get("⟩")

# Import TF after tokenizer
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
except Exception:
    st.error("TensorFlow import failed.")
    st.stop()

# Load encoder & decoder (minimal messages)
def _load_model_min(path: str):
    if not os.path.exists(path):
        return None
    try:
        return tf.keras.models.load_model(path)
    except Exception:
        return None

encoder_model = _load_model_min(ENCODER_PATH)
decoder_model = _load_model_min(DECODER_PATH)

if encoder_model is None or decoder_model is None:
    st.error("Required model files (encoder_model.keras & decoder_model.keras) not found or incompatible.")
    st.stop()

# Attempt to auto-build inference decoder from decoder_model (silent; non-fatal)
inf_decoder_model = None
try:
    from tensorflow.keras import layers, Model, Input
    layers_list = decoder_model.layers
    emb = None
    lstm_layers = []
    dense = None
    for l in layers_list:
        cls = l.__class__.__name__
        if cls == "Embedding" and emb is None:
            emb = l
        elif cls in ("LSTM", "GRU"):
            lstm_layers.append(l)
        elif cls == "Dense" and dense is None:
            dense = l

    if lstm_layers and dense is not None:
        # build stepwise inference decoder
        target_in = Input(shape=(1,), name="inf_target_token")
        x = target_in
        if emb is not None:
            try:
                conf = emb.get_config()
                Emb = layers.Embedding(input_dim=conf["input_dim"], output_dim=conf["output_dim"], name="inf_embedding")
                x = Emb(x)
                Emb.set_weights(emb.get_weights())
            except Exception:
                x = target_in
        state_inputs = []
        new_states = []
        for i, lst in enumerate(lstm_layers):
            units = lst.get_config().get("units")
            h_in = Input(shape=(units,), name=f"state_h_{i}")
            c_in = Input(shape=(units,), name=f"state_c_{i}")
            state_inputs += [h_in, c_in]
            LSTMInf = layers.LSTM(units, return_sequences=False, return_state=True, name=f"inf_lstm_{i}")
            out = LSTMInf(x, initial_state=[h_in, c_in])
            x = out[0]
            new_states += [out[1], out[2]]
            try:
                LSTMInf.set_weights(lst.get_weights())
            except Exception:
                pass
        proj = layers.Dense(dense.get_config().get("units"), activation=dense.get_config().get("activation"), name="inf_dense")
        y = proj(x)
        try:
            proj.set_weights(dense.get_weights())
        except Exception:
            pass
        inf_decoder_model = Model([target_in] + state_inputs, [y] + new_states)
except Exception:
    inf_decoder_model = None

# encoder input size detection
try:
    enc_shape = encoder_model.input_shape
except Exception:
    try:
        enc_shape = tuple(encoder_model.inputs[0].shape.as_list())
    except Exception:
        enc_shape = None
max_encoder_seq_length = int(enc_shape[1]) if enc_shape and len(enc_shape) >= 2 and enc_shape[1] is not None else 22

# ---------------- Prompt templates ----------------
PROMPT_CATEGORIES = {
    "Termination": [
        "Either party may terminate this Agreement for material breach if the other party fails to cure such breach",
        "This Agreement may be terminated by either party upon thirty (30) days' prior written notice",
    ],
    "Confidentiality": [
        "The parties agree that all confidential information disclosed in connection with this Agreement shall",
        "Each party shall keep confidential and not disclose any proprietary information received from the other party",
    ],
    "Governing Law": [
        "This Agreement shall be governed by and construed in accordance with the laws of",
        "The parties submit to the exclusive jurisdiction of the courts of",
    ],
    "Payment": [
        "Payment shall be made within thirty (30) days after receipt of a valid invoice",
        "If payment is not received when due, interest will accrue at the rate of",
    ],
    "Liability": [
        "Except for willful misconduct, neither party shall be liable for indirect or consequential damages",
        "The total liability of either party under this Agreement shall not exceed the amounts paid",
    ],
}

cat = st.selectbox("Category", list(PROMPT_CATEGORIES.keys()))
selected_example = st.selectbox("Choose example prompt", PROMPT_CATEGORIES[cat])
with st.expander("Add custom prompt template (session only)"):
    new_template = st.text_area("New template text", "")
    if st.button("Add template") and new_template.strip():
        PROMPT_CATEGORIES[cat].append(new_template.strip())
        st.success("Template added (session only)")

prompt = st.text_area("Prompt (start typing clause context)", value=selected_example, height=140)

# Validation UI (keeps user informed)
validation_msgs = []
blacklist_hits = contains_blacklisted_phrase(prompt)
if blacklist_hits:
    validation_msgs.append(f"The prompt contains disallowed content or personal data patterns: {blacklist_hits}")
if len(prompt.strip()) < MIN_PROMPT_CHARS:
    validation_msgs.append(f"Prompt is too short (minimum {MIN_PROMPT_CHARS} characters).")
is_relevant, legal_ratio, nonlegal_examples = analyze_relevance(prompt)
if not is_relevant:
    if len(prompt.strip()) == 0:
        validation_msgs.append("Prompt is empty.")
    else:
        msg = f"The prompt appears not to be related to legal clauses (legal keyword match ratio: {legal_ratio:.2f})."
        if nonlegal_examples:
            msg += f" Example non-legal words: {', '.join(nonlegal_examples)}."
        msg += " Please use clause-related keywords (e.g., confidentiality, termination, governing law)."
        validation_msgs.append(msg)
if is_mostly_nonalpha(prompt):
    validation_msgs.append("Prompt appears to contain mostly non-alphabetic or gibberish tokens. Please enter meaningful clause text.")
if validation_msgs:
    for m in validation_msgs:
        st.error(m)

col1, col2 = st.columns([1,1])
with col1:
    method = st.selectbox("Decoding method", ["Greedy (fast)", "Beam search (better)"])
with col2:
    beam_width = st.slider("Beam width (if beam search)", min_value=1, max_value=8, value=3, step=1)
max_len = st.slider("Max generated length (tokens)", min_value=20, max_value=1000, value=200, step=10)

index_to_word = getattr(tokenizer, "index_word", {v:k for k,v in getattr(tokenizer, "word_index", {}).items()})
def safe_idx_to_token(idx: int) -> str:
    return index_to_word.get(idx, "")

def encode_text(text: str):
    seqs = tokenizer.texts_to_sequences([text])
    seq = seqs[0] if seqs else []
    if len(seq) > max_encoder_seq_length:
        seq = seq[:max_encoder_seq_length]
    else:
        seq = seq + [0] * (max_encoder_seq_length - len(seq))
    return np.array([seq], dtype=np.int32)

def extract_probs_from_logits(logits):
    logits = np.array(logits)
    if logits.ndim == 3:
        return logits[0, -1, :]
    if logits.ndim == 2:
        return logits[0, :]
    if logits.ndim == 1:
        return logits
    return logits.reshape(-1)

def run_inf_step(inf_decoder, token_idx: int, states: List[Any]):
    if inf_decoder is None:
        raise RuntimeError("Inference decoder is not available for step-by-step decoding.")
    target_seq = np.array([[token_idx]], dtype=np.int32)
    inputs = [target_seq] + states
    preds = inf_decoder.predict(inputs, verbose=0)
    if isinstance(preds, (list, tuple)):
        logits = preds[0]
        new_states = preds[1:]
    else:
        logits = preds
        new_states = []
    return logits, list(new_states)

def greedy_generate_safe(prompt: str, max_len: int = 200) -> Tuple[Optional[str], Optional[str]]:
    try:
        if inf_decoder_model is None:
            return None, "Inference decoder not available for stepwise decoding."
        enc_in = encode_text(prompt)
        if np.all(enc_in == 0):
            return None, "Prompt encoding produced only padding tokens (unrecognized by tokenizer)."
        enc_states = encoder_model.predict(enc_in, verbose=0)
        if not isinstance(enc_states, (list, tuple)):
            enc_states = [enc_states]
        needed = len(inf_decoder_model.inputs) - 1
        states = [s for s in enc_states]
        while len(states) < needed:
            states.append(states[-1])
        states = states[:needed]
        if START_TOKEN is None:
            return None, "Start token not found in tokenizer."
        current = int(START_TOKEN)
        decoded = []
        for _ in range(max_len):
            logits, new_states = run_inf_step(inf_decoder_model, current, states)
            probs = extract_probs_from_logits(logits)
            if not np.isfinite(probs).all() or np.max(probs) <= 0:
                return None, "Decoder returned invalid probabilities."
            sampled_idx = int(np.argmax(probs))
            if END_TOKEN is not None and sampled_idx == END_TOKEN:
                break
            decoded.append(safe_idx_to_token(sampled_idx))
            current = sampled_idx
            states = new_states
            while len(states) < needed:
                states.append(states[-1])
        out = "".join([t for t in decoded if t not in ("<start>", "<end>", "<s>", "</s>")]).strip()
        if not out:
            return None, "Decoder produced empty output."
        return out, None
    except Exception as ex:
        return None, f"Inference error: {ex}"

def beam_search_generate_safe(prompt: str, beam_width: int = 3, max_len: int = 200) -> Tuple[Optional[str], Optional[str]]:
    try:
        if inf_decoder_model is None:
            return None, "Inference decoder not available for stepwise decoding."
        enc_in = encode_text(prompt)
        if np.all(enc_in == 0):
            return None, "Prompt encoding produced only padding tokens (unrecognized by tokenizer)."
        enc_states = encoder_model.predict(enc_in, verbose=0)
        if not isinstance(enc_states, (list, tuple)):
            enc_states = [enc_states]
        needed = len(inf_decoder_model.inputs) - 1
        states = [s for s in enc_states]
        while len(states) < needed:
            states.append(states[-1])
        states = states[:needed]
        if START_TOKEN is None:
            return None, "Start token not found in tokenizer."
        beams = [(0.0, [], int(START_TOKEN), states)]
        completed = []
        for _ in range(max_len):
            new_beams = []
            for score, token_list, last_token, stt in beams:
                logits, new_states = run_inf_step(inf_decoder_model, last_token, stt)
                probs = extract_probs_from_logits(logits)
                if not np.isfinite(probs).all() or np.max(probs) <= 0:
                    continue
                top_k = np.argsort(probs)[-beam_width:]
                for idx in top_k:
                    p = float(probs[idx])
                    if p <= 0:
                        continue
                    new_score = score - math.log(p + 1e-12)
                    new_token_list = token_list + [int(idx)]
                    if END_TOKEN is not None and int(idx) == END_TOKEN:
                        completed.append((new_score, new_token_list))
                    else:
                        new_beams.append((new_score, new_token_list, int(idx), new_states))
            if not new_beams and not completed:
                break
            beams = sorted(new_beams, key=lambda x: x[0])[:beam_width] if new_beams else []
            if not beams and completed:
                break
        if completed:
            best = sorted(completed, key=lambda x: x[0])[0][1]
        elif beams:
            best = beams[0][1]
        else:
            return None, "No valid candidate sequences produced. Try a different prompt."
        out = "".join([safe_idx_to_token(i) for i in best if safe_idx_to_token(i) not in ("<start>", "<end>")]).strip()
        if not out:
            return None, "Decoder produced empty output."
        return out, None
    except Exception as ex:
        return None, f"Inference error: {ex}"

def tokenizer_maps_prompt(prompt_text: str) -> bool:
    seqs = tokenizer.texts_to_sequences([prompt_text])
    if not seqs:
        return False
    seq = seqs[0]
    return not (len(seq) == 0 or all(int(x) == 0 for x in seq))

if st.button("Generate clause"):
    hits = contains_blacklisted_phrase(prompt)
    if hits:
        st.error(f"Generation blocked: prompt contains disallowed content or personal-data patterns: {hits}")
        st.stop()
    if len(prompt.strip()) < MIN_PROMPT_CHARS:
        st.error(f"Prompt too short. Please enter at least {MIN_PROMPT_CHARS} characters.")
        st.stop()
    is_relevant, legal_ratio, nonlegal_examples = analyze_relevance(prompt)
    if not is_relevant:
        st.error(f"Generation blocked: prompt does not appear related to legal clauses (legal keyword ratio: {legal_ratio:.2f}). Example non-legal words: {', '.join(nonlegal_examples[:6])}.")
        st.stop()
    if is_mostly_nonalpha(prompt):
        st.error("Generation blocked: prompt appears to contain mostly non-alphabetic or gibberish content. Please enter meaningful clause text.")
        st.stop()
    if not tokenizer_maps_prompt(prompt):
        st.error("Prompt is not recognized by the tokenizer. Please use legally relevant terms (e.g., confidentiality, termination, indemnity).")
        st.stop()
    with st.spinner("Generating clause..."):
        try:
            if method.startswith("Greedy"):
                out, err = greedy_generate_safe(prompt, max_len)
            else:
                out, err = beam_search_generate_safe(prompt, beam_width=beam_width, max_len=max_len)
            if err:
                st.error("Generation failed: " + err)
            elif out:
                st.subheader("Generated clause")
                st.write(out)
                st.download_button("Download clause (.txt)", out, file_name="generated_clause.txt")
            else:
                st.warning("No clause generated. Try another prompt or increase max length.")
        except Exception as ex:
            st.error("Unexpected generation error: " + str(ex))

st.markdown("---")
st.caption("Powered by your local LSTM seq2seq model. In-session template additions are temporary.")
