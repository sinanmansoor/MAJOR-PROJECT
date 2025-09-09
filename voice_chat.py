"""
Voice Chat Runner: Speak -> STT -> Emotion -> Gemini -> TTS

Flow per turn:
1) Record 3s (configurable) of mic audio at 16 kHz
    import edge_tts  # type: ignore
            except Exception as e:
                # If VAD fails, fallback to fixed window of what we have
                print(f"[ERROR] VAD failed: {e}; falling back to raw buffer.")
                return _resample_numpy(buf, sr_in, SAMPLE_RATE)

            if ts:
                # Update first and last
                speech_start = ts[0]['start']
                last_speech_end = ts[-1]['end']
                dur_since_last_ms = (len(buf_16k) - last_speech_end) * 1000.0 / SAMPLE_RATE
                speech_dur_ms = (last_speech_end - speech_start) * 1000.0 / SAMPLE_RATE
                if debug:
                    print(f"[DEBUG] speech_ms={speech_dur_ms:.0f}, silence_ms={dur_since_last_ms:.0f}, buf_s={len(buf_16k)/SAMPLE_RATE:.1f}")
                if not started and speech_dur_ms >= min_speech_ms:
                    started = True
                if started and dur_since_last_ms >= silence_ms:
                    # Trim to speech region
                    seg_16k = buf_16k[speech_start:last_speech_end]
                    return seg_16k

            # Guard rails
            if time.time() - start_time > max_seconds:
                if debug:
                    print("[WARN] Max recording time reached; returning buffer.")
                return _resample_numpy(buf, sr_in, SAMPLE_RATE)
    finally:
            print(f"[ERROR] SpeechRecognition fallback failed: {e2}")
            raise


def _pick_first_input_device() -> Optional[int]:
    try:
        devices = sd.query_devices()
    except Exception:
        return None
    best = None
    for i, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0:
            best = i
            break
    return best


def _get_device_info(device_index: Optional[int]) -> Optional[dict]:
    try:
        if device_index is None:
            return sd.query_devices(kind="input")
        return sd.query_devices(device_index)
    except Exception:
        return None


def _open_stream_with_fallback(device_index: Optional[int], debug: bool):
    """Try opening an InputStream with a few samplerate options; return (stream, sr_in).

    Raises on hard failure so caller can decide a higher-level fallback.
    """
    chosen_device = device_index if device_index is not None else _pick_first_input_device()
    devinfo = _get_device_info(chosen_device)
    tried = []
    # Candidates: None (device default), device default SR, our 16k
    sr_candidates = [None]
    if devinfo and isinstance(devinfo.get("default_samplerate", None), (int, float)):
        sr_candidates.append(int(devinfo["default_samplerate"]))
    sr_candidates.append(SAMPLE_RATE)
    last_err = None
    for sr in sr_candidates:
        try:
            stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32", device=chosen_device)
            stream.__enter__()
            sr_in = int(stream.samplerate) if stream.samplerate else (sr or SAMPLE_RATE)
            if debug:
                print(f"[DEBUG] Mic opened (device={chosen_device}, sr={sr_in})")
            return stream, sr_in
        except Exception as e:
            tried.append(str(sr))
            last_err = e
            continue
    raise RuntimeError(f"InputStream open failed (device={chosen_device}) tried sr={tried}: {last_err}")


def _resample_numpy(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    if audio.ndim > 1:
        audio = audio[:, 0]
    ratio = sr_out / float(sr_in)
    x = np.arange(len(audio), dtype=np.float32)
    xi = np.arange(int(len(audio) * ratio), dtype=np.float32) / ratio
    return np.interp(xi, x, audio).astype("float32")


def record_until_silence(
    device_index: Optional[int] = None,
    min_speech_ms: int = 300,
    silence_ms: int = 700,
    max_seconds: float = 20.0,
    debug: bool = True,
) -> np.ndarray:
    """Record until user stops speaking using Silero VAD endpointing.

    - Starts capturing; waits until speech is detected (min_speech_ms).
    - After speech starts, stops when silence >= silence_ms.
    - Returns trimmed segment from first speech to last speech.
    """
    vad = SileroVADWrapper(sampling_rate=SAMPLE_RATE)
    # We'll open the stream at the device's default sample rate for compatibility
    # and resample to 16k after endpointing.
    chunk_frames_16k = int(SAMPLE_RATE * CHUNK_SECONDS)
    segments = []  # type: list[np.ndarray]
    start_time = time.time()
    started = False
    speech_start = 0
    last_speech_end = 0

    if debug:
        print(f"[INFO] Endpointing: min_speech={min_speech_ms}ms, silence_end={silence_ms}ms, max={max_seconds}s")

    # Choose a valid input device if default is invalid
    try:
        stream, sr_in = _open_stream_with_fallback(device_index, debug=debug)
    except Exception as e:
        print(f"[ERROR] Could not open a live mic stream: {e}")
        # HARD FALLBACK: record a short fixed window, then trim with post-VAD
        fallback_sec = min(max_seconds, 10.0)
        print(f"[WARN] Falling back to offline capture ({fallback_sec:.1f}s) with post-VAD trimming.")
        try:
            raw = record_audio(seconds=fallback_sec, device_index=device_index)
        except Exception as e2:
            print(f"[ERROR] Offline capture also failed: {e2}")
            raise
        # Post-VAD trim
        wav = torch.from_numpy(raw).float()
        try:
            ts = vad.get_speech_timestamps(wav, vad.model, sampling_rate=SAMPLE_RATE)
            if ts:
                speech_start = ts[0]['start']
                last_speech_end = ts[-1]['end']
                seg = raw[speech_start:last_speech_end]
                if debug:
                    print(f"[DEBUG] Post-VAD trimmed to {len(seg)/SAMPLE_RATE:.2f}s")
                return seg
            else:
                if debug:
                    print("[DEBUG] No speech found in offline capture; returning raw buffer.")
                return raw
        except Exception as e3:
            print(f"[ERROR] Post-VAD failed: {e3}; returning raw buffer.")
            return raw
    try:
        chunk_frames = int(sr_in * CHUNK_SECONDS)
        while True:
            data, overflowed = stream.read(chunk_frames)
            if overflowed:
                print("[WARN] Input overflow detected.")
            segments.append(data[:, 0].copy())

            # Build current buffer and run VAD timestamps over entire buffer
            buf = np.concatenate(segments, axis=0)
            # Run VAD on 16k space: resample a small section for VAD analysis to keep thresholds consistent
            buf_16k = _resample_numpy(buf, sr_in, SAMPLE_RATE)
            wav = torch.from_numpy(buf_16k).float()
            try:
                ts = vad.get_speech_timestamps(wav, vad.model, sampling_rate=SAMPLE_RATE)
            except Exception as e:
                # If VAD fails, fallback to fixed window of what we have
                print(f"[ERROR] VAD failed: {e}; falling back to raw buffer.")
                return _resample_numpy(buf, sr_in, SAMPLE_RATE)

            if ts:
                # Update first and last
                speech_start = ts[0]['start']
                last_speech_end = ts[-1]['end']
                dur_since_last_ms = (len(buf_16k) - last_speech_end) * 1000.0 / SAMPLE_RATE
                speech_dur_ms = (last_speech_end - speech_start) * 1000.0 / SAMPLE_RATE
                if debug:
                    print(f"[DEBUG] speech_ms={speech_dur_ms:.0f}, silence_ms={dur_since_last_ms:.0f}, buf_s={len(buf_16k)/SAMPLE_RATE:.1f}")
                if not started and speech_dur_ms >= min_speech_ms:
                    started = True
                if started and dur_since_last_ms >= silence_ms:
                    # Trim to speech region
                    seg_16k = buf_16k[speech_start:last_speech_end]
                    return seg_16k

            # Guard rails
            if time.time() - start_time > max_seconds:
                if debug:
                    print("[WARN] Max recording time reached; returning buffer.")
                return _resample_numpy(buf, sr_in, SAMPLE_RATE)
    finally:
        try:
            stream.__exit__(None, None, None)
        except Exception:
            pass


def speak_text(text: str, lang: str = "en", slow: bool = False) -> None:
    if not text:
        return
    tts = gTTS(text=text, lang=lang, slow=slow)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
        tmp_path = fp.name
    try:
        tts.save(tmp_path)
        playsound(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def _emotion_to_style(emo: Dict[str, object]) -> Dict[str, str]:
    primary = str(emo.get("primary", "neutral")).lower()
    val = emo.get("valence")
    aro = emo.get("arousal")
    # Map primary to style
    style_map = {
        "happy": "cheerful",
        "sad": "sad",
        "angry": "angry",
        "fear": "fearful",
        "surprise": "excited",
        "neutral": "empathetic",  # gentle by default
        # 'disgust' often lacks a direct style; fall back to neutral/empathetic
    }
    style = style_map.get(primary, "empathetic")
    # Adjust rate/pitch with arousal a bit
    rate_pct = 0
    pitch_hz = 0
    try:
        if isinstance(aro, (int, float)):
            rate_pct = int(max(-20, min(20, (float(aro) - 0.5) * 60)))
        if isinstance(val, (int, float)):
            pitch_hz = int(max(-50, min(50, float(val) * 40)))
    except Exception:
        pass
    # Only pass widely-supported styles; else set to empty to omit
    allowed = {"cheerful", "sad", "angry", "fearful", "excited", "empathetic"}
    if style not in allowed:
        style = ""
    return {
        "style": style,
        "rate": f"{rate_pct:+d}%",
        "pitch": f"{pitch_hz:+d}Hz",
        "volume": "+0%",
    }


def _ssml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _split_sentences(text: str) -> list[str]:
    # Simple sentence splitter by punctuation; keeps it robust without extra deps
    import re
    parts = re.split(r"([\.\!\?])", text)
    out: list[str] = []
    buf = ""
    for p in parts:
        if p in (".", "!", "?"):
            buf += p
            if buf.strip():
                out.append(buf.strip())
            buf = ""
        else:
            buf += p
    if buf.strip():
        out.append(buf.strip())
    return out


def _build_ssml(text: str, voice: str, style: str, style_degree: float, rate: str, pitch: str, volume: str) -> str:
    # Build SSML with optional express-as and short sentence breaks for natural phrasing
    escaped_sentences = [_ssml_escape(s) for s in _split_sentences(text)]
    inner = "".join(f"{s}<break time=\"200ms\"/>" for s in escaped_sentences)
    prosody = f"<prosody rate=\"{rate}\" pitch=\"{pitch}\" volume=\"{volume}\">{inner}</prosody>"
    if style:
        express = f"<mstts:express-as style=\"{style}\" styledegree=\"{max(0.5, min(2.0, style_degree)):.2f}\">{prosody}</mstts:express-as>"
    else:
        express = prosody
    ssml = (
        f"<speak version=\"1.0\" xmlns:mstts=\"https://www.w3.org/2001/mstts\" xml:lang=\"en-US\">"
        f"<voice name=\"{voice}\">{express}</voice>"
        f"</speak>"
    )
    return ssml


async def _speak_edge_async(ssml: str, voice: str, out_path: str) -> None:
    # When using SSML, voice is already embedded; still pass for consistency
    communicate = edge_tts.Communicate(ssml, voice=voice)
    await communicate.save(out_path)


def speak_text_edge(text: str, emo: Dict[str, object], voice: str = "en-US-JennyNeural", style_degree: float = 1.1) -> None:
    if not text:
        return
    if edge_tts is None:
        print("[WARN] edge-tts not installed; falling back to gTTS.")
        speak_text(text)
        return
    params = _emotion_to_style(emo)
    ssml = _build_ssml(
        text=text,
        voice=voice,
        style=params["style"],
        style_degree=style_degree,
        rate=params["rate"],
        pitch=params["pitch"],
        volume=params["volume"],
    )
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
        tmp_path = fp.name
    try:
        asyncio.run(_speak_edge_async(ssml, voice, tmp_path))
        playsound(tmp_path)
    except Exception as e:
        print(f"[WARN] Edge TTS failed ({e}); falling back to gTTS.")
        speak_text(text)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def chat_turn(seconds: float = 3.0, device_index: Optional[int] = None, name: Optional[str] = None, debug: bool = True, use_advanced: bool = False, endpointing: bool = True, tts_backend: str = "edge", tts_voice: str = "en-US-JennyNeural", tts_style_degree: float = 1.1) -> Dict[str, object]:
    # 1) record (endpointed or fixed window)
    try:
        if endpointing:
            print(f"\n[INFO] Recording until silence... (device={device_index if device_index is not None else 'default'})")
            audio = record_until_silence(device_index=device_index, debug=debug)
        else:
            print(f"\n[INFO] Recording for {seconds:.1f}s... (device={device_index if device_index is not None else 'default'})")
            audio = record_audio(seconds=seconds, device_index=device_index)
    except Exception as e:
        print(f"[ERROR] Recording failed: {e}")
        return {"error": f"recording_failed: {e}"}

    # simple RMS level to indicate mic input strength
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    print(f"[DEBUG] Audio RMS: {rms:.4f}")

    # 2) STT
    transcript = None
    backend = "none"
    try:
        transcript, backend = transcribe_numpy(audio, sr=SAMPLE_RATE)
    except Exception as e:
        print(f"[ERROR] STT failed: {e}")
    print(f"[INFO] STT backend: {backend}")
    print(f"[USER SAID] {transcript if transcript else '(No speech detected)'}")

    # 3) Emotion
    try:
        if use_advanced:
            ser = AdvancedEmotionRecognizer()
            adv = ser.analyze(audio).as_json()
            emo = {
                "primary": adv.get("primary", "neutral"),
                "confidence": adv.get("confidence", 0.0),
                # include dimensional cues if present
                **({k: adv[k] for k in ("valence", "arousal", "dominance") if k in adv}),
            }
        else:
            ser = VoiceEmotionRecognizer()
            emo = ser.classify(audio, sampling_rate=SAMPLE_RATE).as_json()
    except Exception as e:
        print(f"[ERROR] Emotion classification failed: {e}")
        emo = {"primary": "neutral", "confidence": 0.0}
    print(f"[INFO] Emotion: {emo}")

    # 4) Gemini
    reply = ""
    try:
        client = GoogleAIClient()
        utext = transcript or "(No speech detected)"
        reply = client.generate_reply(
            user_text=utext,
            emotion={
                "primary": emo.get("primary", "neutral"),
                "confidence": emo.get("confidence", 0.0),
                **({k: emo[k] for k in ("valence", "arousal", "dominance") if k in emo and emo[k] is not None}),
            },
            personalization={"name": name} if name else None,
            context={"stt_backend": backend, "audio_rms": round(rms, 4)},
        )
        print(f"[ASSISTANT] {reply if reply else '(No content)'}")
    except Exception as e:
        print(f"[ERROR] Gemini call failed: {e}")

    # 5) TTS
    try:
        if reply:
            print("[INFO] Speaking reply...")
            if tts_backend == "edge":
                speak_text_edge(reply, emo, voice=tts_voice, style_degree=tts_style_degree)
            else:
                speak_text(reply)
        else:
            print("[WARN] No reply to speak.")
    except Exception as e:
        print(f"[ERROR] TTS failed: {e}")

    return {"transcript": transcript, "emotion": emo, "reply": reply, "stt_backend": backend, "audio_rms": rms}


def main() -> int:
    parser = argparse.ArgumentParser(description="Voice chat with emotion conditioning (STT -> SER -> Gemini -> TTS)")
    parser.add_argument("--seconds", type=float, default=3.0, help="Seconds to record per turn")
    parser.add_argument("--loop", action="store_true", help="Run continuously until Ctrl+C")
    parser.add_argument("--name", type=str, default=None, help="Optional user name for personalization")
    parser.add_argument("--device", type=int, default=None, help="Mic device index (optional)")
    parser.add_argument("--list-devices", action="store_true", help="List input devices and exit")
    parser.add_argument("--no-debug", action="store_true", help="Disable extra debug prints")
    parser.add_argument("--no-endpoint", action="store_true", help="Disable VAD endpointing (use fixed window)")
    parser.add_argument("--advanced", action="store_true", help="Use advanced emotion model with valence/arousal/dominance")
    parser.add_argument("--tts-backend", type=str, default="edge", choices=["edge", "gtts"], help="Choose TTS backend")
    parser.add_argument("--tts-voice", type=str, default="en-US-JennyNeural", help="Edge TTS voice (e.g., en-US-JennyNeural)")
    parser.add_argument("--tts-style-degree", type=float, default=1.1, help="Edge TTS style degree (0.5-2.0; higher = stronger style)")
    args = parser.parse_args()

    try:
        if args.list_devices:
            print("Available input devices:")
            try:
                for idx, d in enumerate(sd.query_devices()):
                    if d.get("max_input_channels", 0) > 0:
                        name = d.get("name", "?")
                        sr = d.get("default_samplerate", "?")
                        print(f"  [{idx}] {name} | max_in={d.get('max_input_channels')} | default_sr={sr}")
            except Exception as e:
                print(f"[ERROR] Could not list devices: {e}")
            return 0
        endpointing = not args.no_endpoint
        if args.loop:
            print("Speak; recording in a loop. Press Ctrl+C to stop.")
            while True:
                result = chat_turn(
                    seconds=args.seconds,
                    device_index=args.device,
                    name=args.name,
                    debug=(not args.no_debug),
                    use_advanced=args.advanced,
                    endpointing=endpointing,
                    tts_backend=args.tts_backend,
                    tts_voice=args.tts_voice,
                    tts_style_degree=args.tts_style_degree)
                print(result)
                time.sleep(0.2)
        else:
            result = chat_turn(
                seconds=args.seconds,
                device_index=args.device,
                name=args.name,
                debug=(not args.no_debug),
                use_advanced=args.advanced,
                endpointing=endpointing,
                tts_backend=args.tts_backend,
                tts_voice=args.tts_voice,
                tts_style_degree=args.tts_style_degree,
            )
            print(result)
        return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as e:
        print("[FATAL]", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
