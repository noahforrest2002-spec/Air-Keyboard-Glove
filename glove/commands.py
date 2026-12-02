"""Phase-1 and output commands: record, train, calibrate, run, replay, bench."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SIM_SENSORS = ("quat", "bend", "finger")


# ----- sources ---------------------------------------------------------------
def add_source_args(p: argparse.ArgumentParser, sim_default_channels: int = 8) -> None:
    g = p.add_mutually_exclusive_group()
    g.add_argument("--port", default="auto", help="USB serial port (default: auto-detect the ESP32-S3)")
    g.add_argument("--ble", nargs="*", metavar="NAME", help="connect over Bluetooth (optionally by name)")
    g.add_argument("--sim", action="store_true", help="use the simulated glove")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--channels", type=int, default=sim_default_channels, help="EMG channels for --sim")
    p.add_argument("--sim-seed", type=int, default=5, help="simulated user (keep the same for calibrate and run)")
    p.add_argument("--fast", action="store_true", help="with --sim, run faster than real time")


def open_source(args, sensors=SIM_SENSORS, sim_random_taps: float = 0.0):
    """Returns (frames iterator, simulated glove or None, closer).

    The simulated glove does nothing unless scripted or prompted, or ``sim_random_taps``
    (taps per second) is set.
    """
    if args.sim:
        from glove.transport.sim import SimGlove

        hand = sim_hand(args)
        g = SimGlove(n_channels=args.channels, sensors=sensors, seed=args.sim_seed + 100 * hand, hand_id=hand,
                     tap_rate_hz=sim_random_taps, drift_rad_per_s=0.2 if sim_random_taps else 0.02)
        g.scripted = not sim_random_taps
        return g.frames(realtime=not args.fast), g, lambda: None
    if args.ble is not None:
        from glove.transport.ble import BleGlove

        b = BleGlove(args.ble or None).start()
        args.glove_writer = b.write
        return b.frames(), None, b.close
    from glove.transport.serial import SerialGlove

    s = SerialGlove(args.port, args.baud)
    print(f"Reading {s.port}")
    args.serial_reader = s.reader  # lets the viewer show corrupted-frame counts
    args.glove_writer = s.write  # for --hid glove
    return s.frames(), None, s.close


def sim_hand(args) -> int:
    """0 = left, 1 = right (default). Each simulated hand is a different simulated arm."""
    return 0 if getattr(args, "hand", "R") == "L" else 1


def _clock(args):
    return (lambda: 0.0) if getattr(args, "fast", False) else time.monotonic


# ----- record ----------------------------------------------------------------
def record(args) -> int:
    from glove.record.session import SessionWriter
    from glove.transport.sim import tap

    frames, sim, close = open_source(args)
    w = SessionWriter(args.out, user=args.user, sim=bool(sim), channels=args.channels if sim else 0,
                      fs=2000.0)
    try:
        if args.prompted:
            from glove.calib.protocol import Prompter, default_steps, run_protocol

            run_protocol(frames, w, default_steps(args.reps), Prompter(), glove=sim)
        else:
            if sim is not None:  # random single-finger taps so the recording has something in it
                rng = np.random.default_rng(args.sim_seed)
                t, acts = 0.5, []
                while t < args.duration - 0.5:
                    acts.append(tap(t, int(rng.integers(0, 5))))
                    t += float(rng.uniform(0.5, 1.2))
                sim.script(acts)
            clock, start = _clock(args), time.monotonic()
            for f in frames:
                w.add_frame(f, clock())
                if (sim is not None and sim.now >= args.duration) or \
                        (sim is None and time.monotonic() - start >= args.duration):
                    break
    finally:
        close()
    if sim is not None:
        for t, kind, label in sim.truth_events():
            w.add_event(t, kind, label, hand=sim.hand_id)
    print(f"wrote {w.close()}")
    return 0


# ----- train -----------------------------------------------------------------
def train(args) -> int:
    from glove.calib.protocol import Profile, _fit_bend, _fit_imu
    from glove.models.classical import TapDecoder
    from glove.record.session import load_session

    sessions = [load_session(p) for p in args.sessions]
    if len(sessions) >= 2:
        accs = []
        for i, held in enumerate(sessions):
            dec = TapDecoder(model_kind=args.model).fit_sessions([s for j, s in enumerate(sessions) if j != i])
            accs.append(_window_accuracy(dec, held))
        print("leave-one-session-out per-finger accuracy: "
              + ", ".join(f"{Path(s.path).name} {a:.3f}" for s, a in zip(sessions, accs)))
    dec = TapDecoder(model_kind=args.model).fit_sessions(sessions)
    prof = Profile(user=args.user, decoder=dec)
    hand = next(iter(sessions[0].hands))
    _fit_bend(prof, sessions[0], hand)
    _fit_imu(prof, sessions[0], hand)
    print(f"wrote {prof.save(args.out)}")
    return 0


def _window_accuracy(dec, session) -> float:
    """Mean over fingers of balanced (active vs not) accuracy on labelled windows."""
    accs = []
    for h in session.hands:
        x, y = dec.session_dataset(session, h)
        pred = dec.predict_proba(x) > 0.5
        for f in range(5):
            pos, neg = y[:, f] == 1, y[:, f] == 0
            if pos.any() and neg.any():
                accs.append(0.5 * (pred[pos, f].mean() + (~pred[neg, f]).mean()))
    return float(np.mean(accs)) if accs else float("nan")


# ----- calibrate -------------------------------------------------------------
def calibrate(args) -> int:
    from glove.calib.protocol import (
        Prompter,
        QuietPrompter,
        build_profile,
        default_steps,
        run_protocol,
    )
    from glove.record.session import SessionWriter

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    session_path = Path(args.sessions_dir) / f"{args.user}-calib-{stamp}.h5"
    frames, sim, close = open_source(args)
    w = SessionWriter(session_path, user=args.user, sim=bool(sim), channels=args.channels if sim else 0,
                      fs=2000.0, kind="calibration")
    prompter = QuietPrompter() if args.quiet else Prompter()
    print("Calibration: follow the prompts. It takes about 2 minutes.")
    steps = default_steps(args.reps, chords=not args.no_chords,
                          air_hand=sim_hand(args) if args.air else None, air_reps=args.air_reps)
    try:
        run_protocol(frames, w, steps, prompter, glove=sim)
    finally:
        close()
    w.close()
    prof = build_profile(session_path, args.user, model_kind=args.model)
    name = "profile.joblib" if args.hand is None else f"{'left' if args.hand == 'L' else 'right'}.joblib"
    out = prof.save(Path(args.profiles_dir) / args.user / name)
    acc = "n/a" if prof.heldout_accuracy is None else f"{prof.heldout_accuracy:.0%}"
    print(f"session: {session_path}\nprofile: {out}\nheld-out tap accuracy: {acc}")
    if args.air:
        air = "n/a (needs string-reel data)" if prof.air_accuracy is None else f"{prof.air_accuracy:.0%}"
        print(f"held-out air-key accuracy: {air}")
    bad = [i + 1 for i, f in enumerate(prof.channel_quality) if f]
    if bad:
        print(f"check electrodes on channels {bad}: {[prof.channel_quality[i - 1] for i in bad]}")
    if prof.bend_open is not None:
        print(f"string reels: open {prof.bend_open.round().astype(int).tolist()}, "
              f"fist {prof.bend_fist.round().astype(int).tolist()}")
    return 0


# ----- run -------------------------------------------------------------------
def run(args) -> int:
    from glove.calib.protocol import Profile
    from glove.hid import NullSink, make_sink
    from glove.run import Pipeline, script_for_text

    profs = [Profile.load(p) for p in args.profile]
    correct = args.correct if args.correct is not None else args.typing == "air"
    if args.sim and args.typing == "air":
        from glove.intent.airkeys import script_for_air_text
        from glove.transport.sim import SimGlove, SimPair

        mk = lambda h: SimGlove(n_channels=args.channels, sensors=SIM_SENSORS, hand_id=h,
                                seed=args.sim_seed + 100 * h, tap_rate_hz=0)
        pair = SimPair(mk(0), mk(1))
        pair.left.scripted = pair.right.scripted = True
        sim = pair.right
        frames, close = pair.frames(realtime=not args.fast), (lambda: None)
        if args.type_text:
            acts = script_for_air_text(args.type_text, start=3.0, pose_noise=args.pose_noise, seed=args.sim_seed)
            pre = script_for_text("", unpause=True) if args.start_mode == "paused" else []
            pair.right.script(pre + acts[1])
            pair.left.script(acts[0])
            if args.duration is None:
                args.duration = max(a.t for a in acts[0] + acts[1]) + 1.5
    else:
        frames, sim, close = open_source(args)
        if sim is not None and args.type_text:
            sim.script(script_for_text(args.type_text, unpause=args.start_mode == "paused"))
            if args.duration is None:
                args.duration = len(args.type_text) * 0.45 + 3.0
    sink = make_sink(args.hid, getattr(args, "glove_writer", None))
    pipe = Pipeline(profs, sink, start_mode=args.start_mode, typing=args.typing, correct=correct)
    listener = _pause_hotkey(args.pause_key, pipe) if args.pause_key else None
    print(f"Output: {args.hid}. Mode: {pipe.modes.mode}. "
          "All-five-finger chord pauses/resumes; thumb+pinky switches cursor/typing.")
    start, last = time.monotonic(), 0.0
    try:
        for f in frames:
            pipe.feed(f, sim.now if sim is not None else None)
            now = sim.now if sim is not None else time.monotonic() - start
            if now - last >= 1.0:
                last = now
                chord = pipe.chords[-1][1].key if pipe.chords else "-"
                print(f"\r[{now:6.1f}s] mode {pipe.modes.mode:<7} last chord {chord!s:<10}", end="", flush=True)
            if args.duration is not None and now >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        sink.release_all()
        close()
        if listener is not None:
            listener.stop()
    print()
    if isinstance(sink, NullSink):
        print(f"typed: {sink.text!r}   mouse moved {sink.motion}")
    return 0


def _pause_hotkey(key: str, pipe):
    try:
        from pynput import keyboard
    except ImportError:
        print("pause hotkey needs pynput (uv sync --extra hid-desktop); continuing without it")
        return None
    hk = keyboard.HotKey(keyboard.HotKey.parse(key), lambda: pipe.pause("hotkey"))
    listener = keyboard.Listener(on_press=lambda k: hk.press(listener.canonical(k)),
                                 on_release=lambda k: hk.release(listener.canonical(k)))
    listener.start()
    return listener


# ----- replay ----------------------------------------------------------------
def replay(args) -> int:
    from glove.calib.protocol import Profile
    from glove.hid import NullSink
    from glove.models.classical import parse_fingers
    from glove.record.session import load_session
    from glove.run import Pipeline, score_taps

    s = load_session(args.session)
    sink = NullSink()
    pipe = Pipeline(Profile.load(args.profile), sink, start_mode=args.start_mode)
    t0, host0 = time.monotonic(), None
    for frame, host in s.frames():
        if args.realtime:
            host0 = host if host0 is None else host0
            time.sleep(max(0.0, (host - host0) - (time.monotonic() - t0)))
        pipe.feed(frame, host)
    truth = [{"t": e["t"], "kind": "press", "fingers": parse_fingers(e["label"])}
             for kind in ("truth", "onset") for e in s.events_of(kind)]
    print(f"{s.path.name}: {sum(1 for _, e in pipe.finger_events if e.kind == 'down')} finger presses, "
          f"{len(pipe.chords)} chords, typed {sink.text!r}")
    if truth:
        sc = score_taps(pipe.finger_events, truth)
        print(f"vs recorded truth: recall {sc['recall']:.3f}  precision {sc['precision']:.3f}  "
              f"latency p50 {sc['latency_ms_p50']:.0f} ms  p95 {sc['latency_ms_p95']:.0f} ms")
    return 0


# ----- bench -----------------------------------------------------------------
def bench(args) -> int:
    """Per-stage processing time and simulated tap-to-key latency against the 50 ms budget."""
    import tempfile

    from glove.calib.protocol import (
        Profile,
        QuietPrompter,
        build_profile,
        default_steps,
        run_protocol,
    )
    from glove.hid import NullSink
    from glove.record.session import SessionWriter
    from glove.run import Pipeline, score_taps, script_for_text
    from glove.transport.sim import SimGlove

    if args.profile:
        prof = Profile.load(args.profile)
    else:
        print("no --profile: calibrating a simulated user first")
        g = SimGlove(n_channels=args.channels, sensors=SIM_SENSORS, seed=args.sim_seed, tap_rate_hz=0)
        with tempfile.TemporaryDirectory() as d:
            w = SessionWriter(Path(d) / "c.h5", fs=2000.0)
            run_protocol(g.frames(realtime=False), w, default_steps(), QuietPrompter(), glove=g)
            w.close()
            prof = build_profile(Path(d) / "c.h5", "bench")
    g = SimGlove(n_channels=args.channels, sensors=SIM_SENSORS, seed=args.sim_seed, tap_rate_hz=0)
    acts = script_for_text(args.text)
    g.script(acts)
    pipe = Pipeline(prof, NullSink())
    for f in g.frames(realtime=False, duration_s=acts[-1].t + 1.5):
        pipe.feed(f, g.now)
    sc = score_taps(pipe.finger_events, g.truth)
    print("processing time per frame (5 ms of data), ms:")
    for k, (p50, p95) in pipe.timings.summary().items():
        print(f"  {k:<24} p50 {p50:6.3f}   p95 {p95:6.3f}")
    print(f"tap detection after muscle onset (simulated): p50 {sc['latency_ms_p50']:.0f} ms, "
          f"p95 {sc['latency_ms_p95']:.0f} ms  (recall {sc['recall']:.3f}, precision {sc['precision']:.3f})")
    link = {"usb": 5.0, "ble": 15.0}[args.link]
    total = sc["latency_ms_p95"] + link + 5.0  # + link + 10-sample batching on the glove
    verdict = "within" if total <= 50 else "over"
    print(f"estimated p95 end to end over {args.link.upper()}: {total:.0f} ms ({verdict} the 50 ms budget)")
    return 0


# ----- view ------------------------------------------------------------------
def view(args) -> int:
    from glove.ui.model import ViewerModel

    profile = None
    if args.profile:
        from glove.calib.protocol import Profile

        profile = Profile.load(args.profile)
    frames, sim, close = open_source(args, sim_random_taps=1.5)
    reader = getattr(args, "serial_reader", None)
    model = ViewerModel(seconds=args.seconds, mains_hz=args.mains, profile=profile)
    use_text = args.text
    if not use_text:
        try:
            from glove.ui.live_view import run_window
        except ImportError as e:
            print(f"no window available ({e}); install it with `uv sync --extra viewer`, "
                  "showing the terminal view instead")
            use_text = True
    try:
        if use_text:
            from glove.ui.text_view import run_text

            run_text(frames, model, duration=args.duration, sim=sim, reader=reader)
        elif args.screenshot and sim is not None and args.fast:
            run_window(frames, model, screenshot=args.screenshot, feed_seconds=args.duration or 6.0)
            print(f"saved {args.screenshot}")
        else:
            run_window(frames, model, duration=args.duration, screenshot=args.screenshot, reader=reader)
    except KeyboardInterrupt:
        pass
    finally:
        close()
    return 0


# ----- typetest --------------------------------------------------------------
def typetest(args) -> int:
    from glove.typetest import load_phrases, run_live, run_sim, sim_profiles, stamp

    rng = np.random.default_rng(args.seed)
    phrases = load_phrases(args.phrases) if args.phrases else load_phrases()
    if args.shuffle:
        rng.shuffle(phrases)
    phrases = phrases[: args.n]
    correct = args.correct if args.correct is not None else args.typing == "air"
    if args.sim:
        from glove.calib.protocol import Profile

        profiles = [Profile.load(p) for p in args.profile] if args.profile else sim_profiles(args.typing)
        res = run_sim(phrases, profiles, typing=args.typing, correct=correct, wpm_target=args.wpm,
                      pose_noise=args.pose_noise, slip_p=args.slip)
    else:
        from glove.calib.protocol import Profile
        from glove.hid import make_sink
        from glove.run import Pipeline

        if not args.profile:
            raise SystemExit("a live typing test needs --profile (one per glove)")
        sink = make_sink("null")
        pipe = Pipeline([Profile.load(p) for p in args.profile], sink, start_mode="typing",
                        typing=args.typing, correct=correct)
        frames, _, close = open_source(args)
        print("Type each phrase and finish it with enter. Ctrl-C stops early.")
        try:
            res = run_live(phrases, pipe, frames)
        except KeyboardInterrupt:
            res = None
        finally:
            close()
        if res is None:
            return 1
    print(res.table())
    out = res.save(Path(args.sessions_dir) / f"typetest-{stamp()}.json")
    print(f"saved {out}")
    return 0


# ----- label (camera) -------------------------------------------------------------
def label_record(args) -> int:
    import threading

    from glove.label.camera import save_camera
    from glove.record.session import SessionWriter

    w = SessionWriter(args.out, user=args.user, fs=2000.0, kind="camera")
    if args.camera == "sim":
        # simulated glove + simulated webcam, for trying the pipeline without hardware
        from glove.label.sim import render
        from glove.transport.sim import SimGlove

        g = SimGlove(n_channels=args.channels, sensors=SIM_SENSORS, seed=args.sim_seed + 100 * sim_hand(args),
                     hand_id=sim_hand(args), tap_rate_hz=1.2)
        g.curl_log = []
        for f in g.frames(realtime=False, duration_s=args.duration):
            w.add_frame(f, g.now)
        w.close()
        t, lm = render(g.curl_log, g.hand_id, latency_s=0.08)
        save_camera(args.out, t, lm, source="sim")
        print(f"wrote {args.out}: simulated glove + camera, {len(t)} frames")
        return 0

    from glove.label.camera import HandTracker, track

    stop = threading.Event()
    glove_thread = None
    if not args.no_glove:
        frames, _, close = open_source(args)

        def pump():
            for f in frames:
                w.add_frame(f, time.monotonic())
                if stop.is_set():
                    break
            close()

        glove_thread = threading.Thread(target=pump, daemon=True)
        glove_thread.start()
    tracker = HandTracker(mirror=args.mirror)
    start = time.monotonic()
    seen = [0]

    def on_frame(t, lm):
        seen[0] += int(np.isfinite(lm[:, 0, 0]).any())

    print(f"recording camera {args.camera} for {args.duration:.0f} s… tap your fingers on the desk")
    try:
        cam = track(args.camera, tracker, stop=lambda t: t - start >= args.duration, on_frame=on_frame)
    except KeyboardInterrupt:
        cam = None
    finally:
        stop.set()
        tracker.close()
    if glove_thread is not None:
        glove_thread.join(timeout=2)
    if not args.no_glove:
        w.close()
    t, lm = cam.arrays() if cam else (np.zeros(0), np.zeros((0, 2, 21, 3)))
    if args.no_glove:
        w.close()  # an empty session file that holds just the camera track
    save_camera(args.out, t, lm, source=str(args.camera), mirror=bool(args.mirror))
    print(f"wrote {args.out}: {len(t)} camera frames, hands seen in {seen[0]}")
    return 0


def label_detect(args) -> int:
    from collections import Counter

    from glove.label.camera import load_camera
    from glove.label.taps import detect
    from glove.label.tune import load_params

    t, lm = load_camera(args.session)
    taps = detect(t, lm, load_params(args.params))
    dur = (t[-1] - t[0]) if len(t) > 1 else 0.0
    counts = Counter((("left", "right")[tp.hand], tp.label) for tp in taps)
    print(f"{len(taps)} taps in {dur:.0f} s of video ({len(t)} frames)")
    for (hand, finger), n in sorted(counts.items()):
        print(f"  {hand:5} {finger:6} {n}")
    return 0


def label_tune(args) -> int:
    import threading

    from glove.label.camera import HandTracker, save_camera, track
    from glove.label.taps import detect
    from glove.label.tune import grid_search, load_params, match, read_keys, save_params
    from glove.typetest import load_phrases

    phrases = load_phrases()[: args.phrases]
    keys: list = []
    stop = threading.Event()
    tracker = HandTracker(mirror=args.mirror)
    print("Type these lines on your laptop keyboard while the webcam can see your hands.")
    print("Type normally; mistakes don't matter. Press Ctrl-C (or wait) to finish.\n")
    for p in phrases:
        print("   " + p)
    reader = threading.Thread(target=read_keys, args=(stop, keys), daemon=True)
    reader.start()
    start = time.monotonic()
    try:
        cam = track(args.camera, tracker, stop=lambda t: t - start >= args.duration)
    except KeyboardInterrupt:
        cam = None
    finally:
        stop.set()
        tracker.close()
    reader.join(timeout=1)
    t, lm = cam.arrays()
    if args.save:
        save_camera(args.save, t, lm, source=str(args.camera))
    base = load_params(args.params)
    before = match(detect(t, lm, base), keys)
    best, m = grid_search(t, lm, keys, base)
    print(f"\n{len(keys)} key presses, {len(t)} camera frames")
    print(f"default settings: precision {before['precision']:.2f}, recall {before['recall']:.2f}, F1 {before['f1']:.2f}")
    print(f"tuned settings:   precision {m['precision']:.2f}, recall {m['recall']:.2f}, F1 {m['f1']:.2f}, "
          f"camera lag {m['camera_lag_s'] * 1e3:.0f} ms, timing spread {m['timing_sd_ms']:.0f} ms")
    print(f"wrote {save_params(best, args.out, m)}")
    return 0


def label_align(args) -> int:
    from glove.label.align import align_session
    from glove.label.tune import load_params

    for hand, r in align_session(args.session, load_params(args.params)).items():
        name = ("left", "right")[hand] if hand in (0, 1) else str(hand)
        if not r.get("taps"):
            print(f"{name} glove: no camera taps for this hand")
            continue
        print(f"{name} glove: {r['taps']} camera taps, camera {r['lag_s'] * 1e3:.0f} ms behind the EMG, "
              f"{r['labelled']} written as labels")
    print(f"`glove train {args.session} --out …` will now use them")
    return 0


# ----- argparse wiring -------------------------------------------------------
def register(sub) -> None:
    r = sub.add_parser("record", help="Record a session to HDF5")
    add_source_args(r)
    r.add_argument("--out", required=True)
    r.add_argument("--user", default="me")
    r.add_argument("--duration", type=float, default=60.0)
    r.add_argument("--prompted", action="store_true", help="follow the calibration prompts while recording")
    r.add_argument("--reps", type=int, default=10)
    r.set_defaults(func=record)

    t = sub.add_parser("train", help="Train a tap decoder from recorded sessions")
    t.add_argument("sessions", nargs="+")
    t.add_argument("--out", required=True, help="profile file to write, e.g. profiles/me/profile.joblib")
    t.add_argument("--user", default="me")
    t.add_argument("--model", choices=["nnls", "lda", "rf"], default="nnls")
    t.set_defaults(func=train)

    c = sub.add_parser("calibrate", help="Guided ~2-minute calibration; writes a profile")
    add_source_args(c)
    c.add_argument("--user", default="me")
    c.add_argument("--reps", type=int, default=10, help="taps per finger")
    c.add_argument("--no-chords", action="store_true")
    c.add_argument("--model", choices=["nnls", "lda", "rf"], default="nnls")
    c.add_argument("--profiles-dir", default="profiles")
    c.add_argument("--sessions-dir", default="sessions")
    c.add_argument("--quiet", action="store_true", help="don't print prompts (for --sim)")
    c.add_argument("--air", action="store_true", help="add the air-keyboard step (needs pots + finger IMUs)")
    c.add_argument("--air-reps", type=int, default=5, help="passes over this hand's keys")
    c.add_argument("--hand", choices=["L", "R"], help="which glove; saves left.joblib / right.joblib")
    c.set_defaults(func=calibrate)

    u = sub.add_parser("run", help="Live decoding to keyboard and mouse")
    add_source_args(u)
    u.add_argument("--profile", required=True, nargs="+", help="one profile per glove (left and right for air typing)")
    u.add_argument("--typing", choices=["chord", "air"], default="chord")
    u.add_argument("--correct", dest="correct", action="store_true", default=None,
                   help="correct near-miss words (default: on for air typing, off for chords)")
    u.add_argument("--no-correct", dest="correct", action="store_false")
    u.add_argument("--pose-noise", type=float, default=0.05, help="with --sim --typing air: how sloppy the reaches are")
    u.add_argument("--hid", choices=["null", "uinput", "pynput", "glove"], default="null",
                   help="where output goes: null = print only; glove = the glove types as a Bluetooth keyboard")
    u.add_argument("--start-mode", choices=["paused", "cursor", "typing"], default="paused")
    u.add_argument("--duration", type=float)
    u.add_argument("--type-text", help="with --sim: the simulated user types this")
    u.add_argument("--pause-key", help="keyboard hotkey that pauses output, e.g. '<ctrl>+<alt>+p'")
    u.set_defaults(func=run)

    p = sub.add_parser("replay", help="Run a recorded session through the live pipeline and score it")
    p.add_argument("session")
    p.add_argument("--profile", required=True)
    p.add_argument("--start-mode", choices=["paused", "cursor", "typing"], default="typing")
    p.add_argument("--realtime", action="store_true")
    p.set_defaults(func=replay)

    v = sub.add_parser("view", help="Live signal viewer: EMG traces, channel health, fingers, pots, orientation")
    add_source_args(v)
    v.add_argument("--profile", help="show finger activations from this calibrated profile")
    v.add_argument("--seconds", type=float, default=5.0, help="how much EMG history to show")
    v.add_argument("--mains", type=float, default=50.0)
    v.add_argument("--text", action="store_true", help="terminal view instead of a window")
    v.add_argument("--duration", type=float, help="close after this many seconds")
    v.add_argument("--screenshot", help="save a PNG of the window (with --sim --fast: after --duration s of data)")
    v.set_defaults(func=view)

    tt = sub.add_parser("typetest", help="Typing test: words per minute and error rates")
    add_source_args(tt)
    tt.add_argument("--profile", nargs="+", help="one per glove (with --sim: optional, calibrates sim gloves)")
    tt.add_argument("--typing", choices=["chord", "air"], default="chord")
    tt.add_argument("--correct", dest="correct", action="store_true", default=None)
    tt.add_argument("--no-correct", dest="correct", action="store_false")
    tt.add_argument("-n", type=int, default=10, help="number of phrases")
    tt.add_argument("--phrases", help="phrase file, one per line (default: built-in set)")
    tt.add_argument("--shuffle", action="store_true")
    tt.add_argument("--seed", type=int, default=0)
    tt.add_argument("--wpm", type=float, default=20.0, help="with --sim: the simulated typist's speed")
    tt.add_argument("--pose-noise", type=float, default=0.05, help="with --sim --typing air: reach scatter")
    tt.add_argument("--slip", type=float, default=0.0, help="with --sim: chance a press slips to another finger")
    tt.add_argument("--sessions-dir", default="sessions")
    tt.set_defaults(func=typetest)

    lab = sub.add_parser("label", help="Camera labelling: find finger taps with a webcam (MediaPipe)")
    lsub = lab.add_subparsers(dest="label_command", required=True)
    lr = lsub.add_parser("record", help="Record the webcam (and the glove) into a session file")
    add_source_args(lr)
    lr.add_argument("--camera", default="0", help="webcam index, a video file, or 'sim'")
    lr.add_argument("--out", required=True)
    lr.add_argument("--duration", type=float, default=60.0)
    lr.add_argument("--no-glove", action="store_true", help="camera only")
    lr.add_argument("--mirror", action="store_true", help="swap left/right hands")
    lr.add_argument("--user", default="me")
    lr.add_argument("--hand", choices=["L", "R"], help="with --camera sim: which simulated glove")
    lr.set_defaults(func=label_record)
    ld = lsub.add_parser("detect", help="Find taps in a recorded session's camera track")
    ld.add_argument("session")
    ld.add_argument("--params", help="tuned settings from `glove label tune`")
    ld.set_defaults(func=label_detect)
    lt = lsub.add_parser("tune", help="Tune the tap detector by typing on your laptop keyboard")
    lt.add_argument("--camera", default="0")
    lt.add_argument("--duration", type=float, default=60.0)
    lt.add_argument("--phrases", type=int, default=6)
    lt.add_argument("--mirror", action="store_true")
    lt.add_argument("--params", help="settings to start from")
    lt.add_argument("--save", help="also save the camera track to this session file")
    lt.add_argument("--out", default="profiles/me/camera_taps.yaml")
    lt.set_defaults(func=label_tune)
    la = lsub.add_parser("align", help="Line camera taps up with the EMG and write them as training labels")
    la.add_argument("session")
    la.add_argument("--params")
    la.set_defaults(func=label_align)

    b = sub.add_parser("bench", help="Measure processing time and tap-to-key latency on the simulator")
    b.add_argument("--profile")
    b.add_argument("--channels", type=int, default=8)
    b.add_argument("--sim-seed", type=int, default=5)
    b.add_argument("--text", default="the quick brown fox jumps over the lazy dog")
    b.add_argument("--link", choices=["usb", "ble"], default="ble")
    b.set_defaults(func=bench)
