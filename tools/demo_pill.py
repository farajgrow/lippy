"""Manual demo of the pill.

  .venv/bin/python tools/demo_pill.py            cycle every state forever
  .venv/bin/python tools/demo_pill.py 30         cycle for ~30 s, then exit
  .venv/bin/python tools/demo_pill.py choices    "Did you mean…?" view; click an option / ✎ / ✕
  .venv/bin/python tools/demo_pill.py edit       preview; click the text to edit, Enter / Esc
  .venv/bin/python tools/demo_pill.py mini       mini resting pill: hover it, right-click for the
                                                 fake history, click it (or wait) for a hands-free
                                                 cycle: listening -> thinking -> preview -> mini
  .venv/bin/python tools/demo_pill.py mini 20    same, exit after ~20 s

Handler calls are printed. Focus a text editor first to watch focus come back after editing.
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lippy.pill import Pill
from lippy.types import AppState

MODE = sys.argv[1] if len(sys.argv) > 1 else "cycle"
_dur = MODE if MODE.replace(".", "", 1).isdigit() else (sys.argv[2] if len(sys.argv) > 2 else "0")
DURATION_S = float(_dur) if _dur.replace(".", "", 1).isdigit() else 0  # 0 = loop forever

HISTORY = [
    {"text": "Run the tests and show me the diff.", "status": "pasted", "app": "Terminal",
     "t": time.time() - 40},
    {"text": "Can you refactor the roster export so it streams rows instead of loading everything "
             "into memory first, and add a test for the empty roster case?",
     "status": "discarded", "app": "Cursor", "t": time.time() - 600},
    {"text": "Sounds good, see you at three.", "status": "copied", "app": "Slack",
     "t": time.time() - 7200},
    {"text": "Ship it.", "status": "timed out", "app": "Chrome", "t": time.time() - 90000},
]

CHOICES = ["Run the tests and show me the diff.", "Run the test and show me the diff.",
           "Ran the tests and showed me the diff."]
PREVIEW = ("Run the tests and show me the diff.", "run the test and show me the dif")


def install_handlers(pill: Pill, again):
    def on_pick(i):
        print(f"on_pick({i}) -> would paste {CHOICES[i]!r}", flush=True)
        pill.set_state(AppState.SENT)
        threading.Timer(1.5, again).start()

    def on_edit_submit(text):
        print(f"on_edit_submit({text!r})", flush=True)
        pill.set_state(AppState.SENT)
        threading.Timer(1.5, again).start()

    def on_cancel():
        print("on_cancel()", flush=True)
        pill.set_state(AppState.IDLE)
        threading.Timer(1.5, again).start()
    pill.set_handlers(on_pick, on_edit_submit, on_cancel)


def cycle(pill: Pill):
    pill.set_watching(True)
    install_handlers(pill, lambda: None)
    t0 = time.time()

    def wait(s):  # don't advance the script while the user is editing
        time.sleep(s)
        while pill.is_editing():
            time.sleep(0.1)
    while True:
        pill.set_state(AppState.IDLE); wait(1.5)
        pill.set_state(AppState.LISTENING, "run the"); wait(2)
        pill.set_state(AppState.THINKING); wait(1)
        for t in ("Run", "Run the", "Run the tests and", "Run the tests and show me the diff"):
            pill.set_state(AppState.THINKING, t); wait(0.4)
        pill.set_state(AppState.PREVIEW, *PREVIEW); wait(3)
        pill.set_state(AppState.PREVIEW,
                       "Please explain what this file does, then write a summary of today's changes "
                       "for the team and open a pull request when you are done with it, thanks a lot.",
                       "explain what this file does"); wait(3)
        pill.show_choices(CHOICES, "run the test and show me the dif"); wait(4)
        pill.set_state(AppState.SENT); wait(2)
        pill.set_state(AppState.ERROR, "Didn't catch that. Try again."); wait(2.5)
        if DURATION_S and time.time() - t0 > DURATION_S:
            pill.call_soon(lambda: __import__("os")._exit(0))
            return


def mini(pill: Pill):
    """Mini resting pill + a hands-free cycle, started by clicking the mini pill (or every 8 s)."""
    busy = threading.Event()
    stop = threading.Event()
    t0 = time.time()

    def run_cycle():
        if busy.is_set():
            return
        busy.set()
        stop.clear()

        def on_stop():
            print("on_stop()  (clicked the listening pill)", flush=True)
            stop.set()

        def go():
            pill.set_handsfree(True, on_stop)
            pill.set_state(AppState.LISTENING, "")
            stop.wait(3.0)
            pill.set_handsfree(False)
            pill.set_state(AppState.THINKING); time.sleep(0.6)
            for t in ("Run", "Run the tests", "Run the tests and show me the diff"):
                pill.set_state(AppState.THINKING, t); time.sleep(0.35)
            pill.set_state(AppState.PREVIEW, *PREVIEW); time.sleep(2.5)
            while pill.is_editing():
                time.sleep(0.1)
            pill.set_state(AppState.SENT); time.sleep(1.5)
            pill.set_state(AppState.IDLE)
            HISTORY.insert(0, {"text": PREVIEW[0], "status": "pasted", "app": "Demo",
                               "t": time.time()})
            busy.clear()
        threading.Thread(target=go, daemon=True).start()

    def on_click():
        print("on_click()  -> start hands-free dictation", flush=True)
        run_cycle()

    def get_history():
        print(f"get_history() -> {len(HISTORY)} entries", flush=True)
        return list(HISTORY)

    def on_history_pick(text):
        print(f"on_history_pick({text!r})  -> would copy to clipboard", flush=True)

    pill.set_mini_handlers(on_click, get_history, on_history_pick)
    install_handlers(pill, lambda: None)
    pill.set_mini_status("loading")

    def driver():
        time.sleep(2.0)
        pill.set_mini_status("ready")
        print("mini: ready (hover it, right-click for history, click to dictate)", flush=True)
        while True:
            time.sleep(8.0)
            if DURATION_S and time.time() - t0 > DURATION_S:
                pill.call_soon(lambda: __import__("os")._exit(0))
                return
            run_cycle()
    threading.Thread(target=driver, daemon=True).start()


def main():
    pill = Pill()
    if MODE == "mini":
        mini(pill)
        pill.run()
        return
    if MODE == "choices":
        def again():
            pill.show_choices(CHOICES, "run the test and show me the dif")
        install_handlers(pill, again)
        again()
    elif MODE == "edit":
        def again():
            pill.set_state(AppState.PREVIEW, *PREVIEW)
        install_handlers(pill, again)
        again()
    else:
        from lippy.hotkey import Hotkey
        hk = Hotkey(lambda: print("hold start"), lambda: print("hold end"), lambda: print("tap"))
        hk.start()
        threading.Thread(target=cycle, args=(pill,), daemon=True).start()
    pill.run()


if __name__ == "__main__":
    main()
