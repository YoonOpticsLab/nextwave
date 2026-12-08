"""Where NextWave's Python side reads settings from and writes files to.

config folder: this system's settings (config.json, ui_state.json, the XML, influence matrix,
               DM files). Given on the command line: nextwave_ui.py <config folder>.
output folder: everything the program writes (.npy/.txt debug files, index.html, logs/).
"""
import os

CONFIG_DIR = "."
OUTPUT_DIR = "output"

def set_config_dir(path):
    global CONFIG_DIR
    CONFIG_DIR = path

def config_path(name):
    """A file in the config folder. Absolute paths are returned unchanged."""
    return name if os.path.isabs(name) else os.path.join(CONFIG_DIR, name)

def output_path(name):
    """A file in the output folder (created if needed)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return os.path.join(OUTPUT_DIR, name)
