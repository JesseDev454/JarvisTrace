"""Disposable Compose recorder test. Sink validates hook transport, not backend indexing."""
from pathlib import Path
import subprocess
import secrets
import os
import time
import json
import sys
import tempfile


def main(clip):
    env = dict(os.environ, JARVISTRACE_MEDIAMTX_TOKEN=secrets.token_hex(32))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"sink.py").write_text("""
from http.server import BaseHTTPRequestHandler, HTTPServer
import os,json,hmac
from pathlib import Path
class Hook(BaseHTTPRequestHandler):
    def do_POST(self):
        ok = hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+os.environ['JARVISTRACE_MEDIAMTX_TOKEN'])
        if not ok or self.path!='/api/mediamtx/segment':
            self.send_error(401)
            return
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        p=Path(body['segment_path'])
        assert p.parent==Path('/recordings/bench') and p.stat().st_size and body['path']=='bench'
        print('validated',p,p.stat().st_size,flush=True)
        self.send_response(202)
        self.end_headers()
HTTPServer(('127.0.0.1',8770),Hook).serve_forever()
""")
        (root/"compose.yml").write_text("""
services:
  recorder:
    image: jtgateb384-mediamtx
    environment:
      - MTX_RTSPADDRESS=:8554
      - JARVISTRACE_MEDIAMTX_TOKEN
    ports: ['127.0.0.1::8554']
    volumes: ['segments:/recordings']
  sink:
    image: jtgateb384-mediamtx
    entrypoint: [python, /sink.py]
    network_mode: service:recorder
    environment: [JARVISTRACE_MEDIAMTX_TOKEN]
    volumes: ['./sink.py:/sink.py:ro', 'segments:/recordings:ro']
volumes:
  segments:
""")
        name = "jtprobe"+secrets.token_hex(4)
        def dc(*args):
            return subprocess.check_output(["docker","compose","-p",name,"-f",str(root/"compose.yml"),*args],
                                           text=True,env=env,timeout=40)
        try:
            dc("up","-d")
            for i in range(2):
                if i:
                    dc("restart","recorder","sink")
                time.sleep(2)
                dc("exec","-T","recorder","python","-c",
                   "from http.client import HTTPConnection; c=HTTPConnection('127.0.0.1',8770,timeout=3); "
                   "c.request('POST','/api/mediamtx/segment',b'{}',{'Authorization':'Bearer invalid'}); "
                   "assert c.getresponse().status==401")
                addr=dc("port","recorder","8554").strip()
                subprocess.run(["ffmpeg","-v","error","-re","-i",clip,"-t","4","-an","-c:v","copy",
                                "-f","rtsp","-rtsp_transport","tcp","rtsp://"+addr+"/bench"],check=True,timeout=20)
                time.sleep(2)
                assert dc("logs","sink").count("validated ") == i+1
                assert not dc("exec","-T","recorder","ls","-A","/recordings/.notifications").strip()
        finally:
            print(dc("logs"))
            dc("down","-v")


if __name__=="__main__":
    main(sys.argv[1])
