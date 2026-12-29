"""Local bridge that chains pose_app.py results into app.py.

app.py listens on 127.0.0.1 only. pose_app.py sends one JSON line per request:
    {"cmd": "ping"}                                  -> {"ok": true}
    {"cmd": "offload"}                               -> unloads app.py's SD pipe so pose_app gets the VRAM and RAM
    {"cmd": "restore"}                               -> reloads it (sent when the pose run fails)
    {"cmd": "run", "image": path, "config": path, "control": path|None}
                                                     -> app.py loads the image + config and generates; "control" is the
                                                        OpenPose skeleton so the new pose survives the inpaint
    {"cmd": "state"}                                 -> app.py status (for debugging)
If app.py is not running, launch_app() starts it with the same request as CLI arguments.
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HOST = '127.0.0.1'
PORT = int(os.environ.get('DIFFUVISION_CHAIN_PORT', '47821'))
BASE_DIR = Path(__file__).resolve().parent.parent
APP_PATH = BASE_DIR / 'app.py'
CHAIN_DIR = BASE_DIR / 'output' / 'pose_chain'
DEFAULT_CHAIN_CONFIG = 'config/sd/default.json'


def resolve_config(path):
    path = Path(path or DEFAULT_CHAIN_CONFIG)
    return path if path.is_absolute() else BASE_DIR / path


def send(message, timeout=5.0):
    """Send one request to a running app.py. Returns its reply, or None when app.py is not listening."""
    try:
        with socket.create_connection((HOST, PORT), timeout=timeout) as conn:
            conn.settimeout(timeout)
            conn.sendall(json.dumps(message).encode('utf-8') + b'\n')
            with conn.makefile('r', encoding='utf-8') as reader:
                line = reader.readline()
        return json.loads(line) if line else None
    except (OSError, ValueError):
        return None


def serve(handler):
    """Start the app.py listener in a daemon thread. Returns False if another app.py already owns the port."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
        server.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        server.bind((HOST, PORT))
    except OSError:
        server.close()
        return False
    server.listen(4)

    def answer(conn):
        with conn:
            try:
                conn.settimeout(120)
                with conn.makefile('r', encoding='utf-8') as reader:
                    message = json.loads(reader.readline() or '{}')
                reply = handler(message) or {'ok': False}
            except Exception as error:
                reply = {'ok': False, 'error': str(error)}
            try:
                conn.sendall(json.dumps(reply).encode('utf-8') + b'\n')
            except OSError:
                pass

    def loop():
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            threading.Thread(target=answer, args=(conn,), daemon=True).start()

    threading.Thread(target=loop, daemon=True, name='chain-bridge').start()
    return True


def trim_memory():
    """Windows: push this idle process's leftover pages out of physical RAM so app.py has room to load its model."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        ctypes.windll.psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess())
    except Exception:
        pass


def save_result(image, source_path=None, skeleton=None):
    """Save the pose result (and its OpenPose skeleton, sized to match) as lossless PNGs so app.py gets exactly the same pixels."""
    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(source_path).stem if source_path else 'pose'
    path = CHAIN_DIR / f'{stem}_pose_{time.strftime("%Y%m%d_%H%M%S")}.png'
    image.convert('RGB').save(path, compress_level=1)
    control_path = None
    if skeleton is not None:
        control_path = path.with_name(f'{path.stem}_openpose.png')
        skeleton.convert('RGB').resize(image.size).save(control_path, compress_level=1)
    return path, control_path


def offload_app(status=None, wait_seconds=900):
    """Ask a running app.py to free VRAM. Waits while it is busy. Returns True when VRAM is free or app.py is closed."""
    deadline = time.time() + wait_seconds
    told = False
    while True:
        reply = send({'cmd': 'offload'}, timeout=120)
        if reply is None or reply.get('ok'):
            return True
        if time.time() > deadline:
            return False
        if not told and status:
            status('Waiting for DiffuVision to finish its current job...')
            told = True
        time.sleep(2)


def run_in_app(image_path, config_path=DEFAULT_CHAIN_CONFIG, control_path=None):
    """Hand the image (plus optional OpenPose skeleton that keeps the new pose) to app.py,
    starting app.py if it is not running. Returns 'sent' or 'launched'."""
    config_path = str(resolve_config(config_path))
    control = str(control_path) if control_path else None
    reply = send({'cmd': 'run', 'image': str(image_path), 'config': config_path, 'control': control})
    if reply and reply.get('ok'):
        return 'sent'
    if reply is not None:
        raise RuntimeError(reply.get('error', 'DiffuVision refused the request.'))
    args = [sys.executable, str(APP_PATH), '--chain-input', str(image_path), '--chain-config', config_path]
    if control:
        args += ['--chain-control', control]
    subprocess.Popen(args, cwd=str(BASE_DIR), creationflags=getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0))
    return 'launched'


def parse_args(argv):
    """Read --chain-input / --chain-config / --chain-control from app.py's command line."""
    def value(name):
        if name in argv:
            index = argv.index(name)
            if index + 1 < len(argv):
                return argv[index + 1]
        return None
    image = value('--chain-input')
    return (image, str(resolve_config(value('--chain-config'))), value('--chain-control')) if image else None
