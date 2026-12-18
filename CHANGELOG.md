# Changelog

## 0.4.0

- Several people in view are recognised at once with `Identity(recognize_liveness=False)`. Before,
  two faces in view meant nobody was recognised. Arrived and left events fire for each person, and
  the new `people_here()` returns everyone, nearest first. Enrolment still needs exactly one face.
- `facing()` returns the known person who is alone in view and facing the camera, so an app can
  tell that speech is probably meant for it.
- `store.rename_person()` and `store.delete_memory()`, for apps that let people correct what is saved.
- With a long `interval_s`, someone recognised for the first time gets a second look at once instead
  of after the pause, so they count as arrived sooner.

## 0.3.0

- Faces are detected on a copy of the frame at most 640 pixels wide, then recognised at full
  resolution. On a Reachy Mini Wireless this halves the time per frame (about 0.75 s to 0.37 s), so
  the head-turn check sees enough frames.
- Faces scoring 0.85 to 0.9 are no longer dropped: OpenCV's own 0.9 cutoff was overriding cheta's.
- `Identity(recognize_liveness=False)` recognises people at once, without a head turn. A photo is
  recognised too, so call the new `verify_live(person)` before sharing anything private. Enrolment
  still needs the head turn.
- `Identity(interval_s=...)` sets the pause between background looks, to save CPU.
- Without liveness, `who_is_here()` takes a fresh look for up to two seconds instead of one frame.

## 0.2.0

Much lighter install: torch, speechbrain and sentence-transformers are gone.

- Speaker recognition and memory search now run on onnxruntime. Same weights as before, so
  embeddings are unchanged (cosine similarity >= 0.9999999 against the torch pipeline) and people
  enrolled with 0.1.0 keep working.
- The ECAPA speaker model is now an ONNX export hosted at `Ransom070/cheta-ecapa-onnx`
  (`scripts/export_ecapa_onnx.py` recreates it). The old `speechbrain/...` download is no longer used.
- `opencv-python` is replaced by `opencv-python-headless`, so cheta no longer clashes with apps that
  ship their own OpenCV build.
- `python -m cheta.models` also takes group names: `face`, `voice`, `memory`.
- If you had cached models from 0.1.0, run `python -m cheta.models` once to fetch the new ECAPA file.

## 0.1.0

First release.

- `Identity` API: `enroll`, `who_is_here`, `on_person_arrived`, `on_person_left`, `start`, `stop`,
  `remember`, `recall`, `forget`, `export`.
- Face recognition (YuNet + SFace) and voice recognition (Silero VAD + ECAPA), fused into one
  confidence.
- Head-turn liveness during enrolment and recognition.
- Encrypted SQLite storage of face/voice embeddings and memory text; raw images and audio are never
  stored; hard delete on `forget`.
- The OS keyring call times out after 5 s and falls back to a 0600 key file. If a database already
  exists and the keyring is unresponsive with no key file, cheta refuses instead of creating a new
  key that would orphan the data.
- Per-person semantic memory with optional expiry. Memory text and memory embeddings are both
  encrypted; search decrypts one person's memories and ranks them in NumPy (no sqlite-vec).
- Every model is pinned to the exact Hugging Face commit cheta was tested with.
- `Identity(single_modality_factor=...)` sets the confidence penalty for a lone face or voice.
- `cheta calibrate DIR` recommends a `voice_threshold` from your own recordings.
- Reachy Mini support (`cheta[robot]`) and `examples/greeter.py`.
- CLI: `cheta enroll | list | forget | demo | listen | remember | recall`.
