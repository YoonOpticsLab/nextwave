"""Logging for the NextWave Python programs (UI, calibration).

Call nwlog.setup("ui") once at startup. After that:
  - Messages go to the console and to output/logs/<name>_<date>_<time>.log, in the same format as the
    engine's log (output/logs/engine_...), so the two files line up by timestamp.
  - Plain print() output is logged too (info level), and anything written to stderr is logged
    at error level, so old print() calls and warnings from libraries still end up in the file.
  - Uncaught exceptions (with traceback) are logged before the program exits.

In modules, prefer a named logger:
    log = logging.getLogger("sockets")
    log.warning("Waiting for engine on port %d", port)
"""
import faulthandler
import logging
import os

LOG_DIR = os.path.join("output", "logs")
import sys
import time

FORMAT = "[%(asctime)s.%(msecs)03d] [%(name)-11s] [%(levelname)s] %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"


class _StreamToLog:
    """File-like object that turns written text into one log record per line."""

    def __init__(self, logger, level, original):
        self.logger = logger
        self.level = level
        self.original = original  # Real stream, for fileno() etc.
        self.buffer_text = ""
        self.busy = False  # Guards against loops if logging itself writes to this stream

    def write(self, text):
        if self.busy:
            return len(text)
        self.buffer_text += text
        while "\n" in self.buffer_text:
            line, self.buffer_text = self.buffer_text.split("\n", 1)
            self._emit(line)
        return len(text)

    def flush(self):
        if self.buffer_text:
            self._emit(self.buffer_text)
            self.buffer_text = ""

    def _emit(self, line):
        line = line.rstrip()
        if not line:
            return
        self.busy = True
        try:
            self.logger.log(self.level, line)
        finally:
            self.busy = False

    def isatty(self):
        return False

    @property
    def encoding(self):
        return getattr(self.original, "encoding", "utf-8")

    def fileno(self):
        return self.original.fileno()


def setup(name, level=logging.INFO):
    """Set up console + file logging for this program. Returns the log file path."""
    os.makedirs(LOG_DIR, exist_ok=True)
    filename = os.path.join(LOG_DIR, time.strftime(name + "_%Y-%m-%d_%H-%M-%S.log"))
    formatter = logging.Formatter(FORMAT, DATEFMT)

    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    file_handler = logging.FileHandler(filename, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console = sys.__stdout__ or sys.__stderr__  # None under pythonw: then file only
    if console is not None:
        console_handler = logging.StreamHandler(console)  # The real console, not the redirect below
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    logger = logging.getLogger(name)
    sys.stdout = _StreamToLog(logger, logging.INFO, sys.__stdout__)
    sys.stderr = _StreamToLog(logger, logging.ERROR, sys.__stderr__)

    def log_uncaught(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))

    sys.excepthook = log_uncaught

    # Native crashes (segfaults, access violations) in this process: dump the Python traceback
    # of every thread into the same log file. The file object must stay open, so keep it global.
    global _crash_file
    _crash_file = open(filename, "a", encoding="utf-8")
    faulthandler.enable(file=_crash_file, all_threads=True)

    logger.info("Logging to %s", filename)
    return filename
