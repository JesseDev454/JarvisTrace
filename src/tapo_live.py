"""Windows-only, opt-in camera publishers for the local JarvisTrace supervisor."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from urllib.parse import urlsplit


class Blob(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('data', ctypes.c_void_p)]


def protect(data, *, decrypt=False):
    # Windows DPAPI, current account only. Never allow UI or machine-wide keys.
    buf = ctypes.create_string_buffer(data)
    source, target = Blob(len(data), ctypes.addressof(buf)), Blob()
    fn = ctypes.windll.crypt32.CryptUnprotectData if decrypt else ctypes.windll.crypt32.CryptProtectData
    if not fn(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise RuntimeError("Camera profile unavailable for this Windows user")
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(target.data))


def profile():
    return Path(os.environ['LOCALAPPDATA']) / 'JarvisTrace' / 'cameras.dpapi'


def storage_available():
    # Reserve space for jobs already queued. Never prune recordings or evidence.
    return shutil.disk_usage(Path(__file__).resolve().parents[1]).free >= 30 * 1024**3


def validate(item):
    uri = urlsplit(item['url'])
    if (not re.fullmatch(r'[A-Za-z0-9_-]+', item['alias']) or
            not re.fullmatch(r'[A-Za-z0-9_-]+', item['camera']) or
            item['fps'] not in ('25', '50/3', '15', '20', '30') or
            uri.scheme != 'rtsp' or uri.port != 554 or uri.path != '/stream1' or
            uri.query or uri.fragment or not uri.username or not uri.password or
            uri.hostname != item['host'] or not item['host'].startswith('192.168.') or
            not re.fullmatch(r'[0-9a-f]{2}(-[0-9a-f]{2}){5}', item['mac']) or
            re.search(r"[\s'\\\x00-\x1f]", item['url'])):
        raise ValueError('Invalid local camera profile')
    socket.inet_pton(socket.AF_INET, item['host'])


def load():
    if not profile().exists():
        return []
    cameras = json.loads(protect(profile().read_bytes(), decrypt=True))
    for item in cameras:
        validate(item)
    return cameras


def check_device(item):
    # Fail closed on DHCP reassignment instead of sending credentials to another device.
    with socket.create_connection((item['host'], 554), timeout=2):
        pass
    arp = subprocess.check_output(['arp.exe', '-a', item['host']], timeout=4)
    return any(line.split()[:2] == [item['host'].encode(), item['mac'].encode()]
               for line in arp.lower().splitlines())


def enroll(devices):
    from urllib.request import build_opener, ProxyHandler
    from src.stage12_workspace import PostgresWorkspaceStore
    store = PostgresWorkspaceStore()
    api = build_opener(ProxyHandler({}))
    if profile().exists():
        raise FileExistsError('Existing local profile preserved')
    for item in devices:
        alias = item['alias']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', alias):
            raise ValueError('Invalid path')
        row = store.camera_for_mtx_path(alias)
        if not row or row['camera_id'] != item['camera'] or row['source_type'] != 'rtsp':
            raise ValueError('Check camera registration')
        with api.open('http://127.0.0.1:9997/v3/config/paths/get/' + alias, timeout=4) as r:
            item['url'] = json.load(r)['source']
        validate(item)
        if not check_device(item):
            raise ValueError('Camera address changed')
    encrypted = protect(json.dumps(devices).encode())
    if json.loads(protect(encrypted, decrypt=True)) != devices:
        raise RuntimeError('Cannot recover profile')
    profile().parent.mkdir(parents=True, exist_ok=True)
    with profile().open('xb') as out:
        out.write(encrypted)


def command(item):
    validate(item)
    # Send the private URL via an anonymous pipe, never argv, disk, logs or relay API.
    playlist = ('ffconcat version 1.0\nfile ' + item['url'] +
                '\noption rtsp_transport tcp\noption timeout 8000000\n').encode()
    args = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-protocol_whitelist',
            'pipe,rtsp,tcp,rtp,udp', '-f', 'concat', '-safe', '0', '-i', 'pipe:0',
            '-map', '0:v:0', '-an', '-sn', '-dn', '-map_metadata', '-1',
            '-vf', 'fps=' + item['fps'], '-c:v', 'h264_nvenc', '-preset', 'p3',
            '-pix_fmt', 'yuv420p', '-b:v', '3M', '-maxrate', '5M', '-bufsize', '6M',
            '-bf', '0', '-g', '50' if item['fps'] == '50/3' else item['fps'],
            '-f', 'rtsp', '-rtsp_transport', 'tcp', 'rtsp://127.0.0.1:8554/' + item['alias']]
    return args, playlist


class Camera:
    def __init__(self, item):
        self.item = item
        self.proc = None
        self.retry = self.check_at = 0
        self.delay = 1

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=6)
        self.proc = None

    def tick(self, store):
        now = time.monotonic()
        if now < self.retry:
            return
        item = self.item
        try:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError('Publisher exited')
            if now < self.check_at and self.proc:
                return
            if not storage_available():
                self.close()
                print(item['camera'], 'recording paused: less than 30 GiB free', flush=True)
                self.retry = now + 60
                return
            row = store.camera_for_mtx_path(item['alias'])
            if not row or row['camera_id'] != item['camera'] or row['source_type'] != 'rtsp':
                self.close()
                self.retry = now + 5
                return
            self.check_at = now + 5
            if self.proc:
                if now - self.started > 60:
                    self.delay = 1
                return
            if not check_device(item):
                raise RuntimeError('Camera address mismatch')
            args, data = command(item)
            self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
            self.started = now
            with self.proc.stdin as pipe:
                pipe.write(data)
            print(item['camera'], 'starting video-only publisher', flush=True)
        except Exception as exc:
            self.close()
            print(item['camera'], type(exc).__name__, 'retry in', self.delay, 'seconds', flush=True)
            self.retry = now + self.delay
            self.delay = min(30, 2*self.delay)
