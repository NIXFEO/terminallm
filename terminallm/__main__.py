"""The command: what `terminallm`, `tllm` and `python -m terminallm` start.

Everything else is loaded from inside `main`. Loading takes the first instants
of every start, and Ctrl+C pressed then ends the command with one line, not
with a Python traceback. So this file loads nothing itself, not even `typing`:
what is loaded before `main` runs is loaded where nothing can take the key."""

import sys

INTERRUPTED = 130  # the exit status a shell gives for a command ended by Ctrl+C


def main(argv=None) -> int:
    pressed = []  # Ctrl+C while the rest loads
    try:
        run = _load(pressed)
    except KeyboardInterrupt:
        pressed.append(None)
    except Exception:
        if not pressed:
            raise  # the loading itself failed; after Ctrl+C, the failure is what a module made of the key
    if pressed:
        try:
            sys.stderr.write("\nInterrupted while TerminaLLM was loading: nothing was started.\n")
        except Exception:  # noqa: BLE001 - no stderr to write on (closed, or gone): the status still says it
            sys.stderr = None  # nor is the line tried again as Python ends: the status would become 120
        return INTERRUPTED
    return run(argv)


def _load(pressed: list):
    """`cli.main`, with the rest of the command loaded. Ctrl+C pressed meanwhile is added to `pressed`,
    because the interruption it raises does not always come back: a module that is loading can take it
    for a failure of what it loads and go on without (the standard library does so for the fast variant
    of one of its modules), and Python only prints one that falls where nothing can be raised (the end
    of an object, a callback). The command would then start as if nothing had been pressed."""
    import signal

    def note(number, frame):
        pressed.append(number)
        signal.default_int_handler(number, frame)  # raises the interruption, as when the key is Python's

    told = sys.unraisablehook

    def tell(unraisable):
        """What Python cannot raise is printed as before, but for an interruption once a key was noted:
        that key ends the command with its line, not with a traceback and the command going on."""
        if not (pressed and issubclass(unraisable.exc_type, KeyboardInterrupt)):
            told(unraisable)

    try:
        try:
            if signal.getsignal(signal.SIGINT) is signal.default_int_handler:  # not where the key is ignored
                signal.signal(signal.SIGINT, note)
                sys.unraisablehook = tell
        except ValueError:  # not the main thread: the key is not raised here, and is not ours to take
            pass
        from .cli import main as run
        return run
    finally:
        while True:  # a key that falls here is noted too, and what was taken is given back all the same
            try:
                if signal.getsignal(signal.SIGINT) is note:
                    signal.signal(signal.SIGINT, signal.default_int_handler)
                if sys.unraisablehook is tell:
                    sys.unraisablehook = told
                break
            except KeyboardInterrupt:
                pressed.append(None)


if __name__ == "__main__":
    sys.exit(main())
