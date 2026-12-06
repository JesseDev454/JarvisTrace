import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from src.appearance_thumbnail import representative_jpeg
from src.playback_timing import PresentationTimingError, representative_frame, verify_observation_times
from src.stage12_ingest import inspect_mp4


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'Requires local FFmpeg and FFprobe')
class PlaybackTimingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def video(self, name, *, irregular=False):
        path = self.root / name
        command = ['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=10:duration=1']
        if irregular:
            command += ['-vf', r'select=not(eq(n\,1))', '-fps_mode', 'vfr']
        subprocess.run([*command, '-an', '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', str(path)],
                       capture_output=True, check=True, timeout=20)
        return path

    def probe(self, path):
        output = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                          '-show_entries', 'frame=best_effort_timestamp_time',
                                          '-of', 'json', str(path)], timeout=20)
        return [float(row['best_effort_timestamp_time']) for row in json.loads(output)['frames']]

    def test_cfr_history_and_crop_match_decoded_frame(self):
        path = self.video('fixed.mp4')
        stream = path.read_bytes()
        times = self.probe(path)
        self.assertEqual(verify_observation_times(io.BytesIO(stream), {0: 0, 4: .4}), {0: 0, 4: .4})
        jpeg = representative_jpeg(io.BytesIO(stream), {'frame': 4, 'seconds': times[4], 'box': [2, 3, 30, 37]})
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        with self.assertRaisesRegex(PresentationTimingError, 'outside'):
            verify_observation_times(io.BytesIO(stream), {50: 5})

    def test_vfr_ingest_rejects_and_crops_require_actual_presentation_time(self):
        path = self.video('irregular.mp4', irregular=True)
        source = path.read_bytes()
        times = self.probe(path)
        self.assertEqual(times[:3], [0, .2, .3])
        with self.assertRaisesRegex(ValueError, 'constant-frame-rate'):
            inspect_mp4(path)
        with self.assertRaisesRegex(PresentationTimingError, 'presentation clock'):
            verify_observation_times(io.BytesIO(source), {1: .1})
        with self.assertRaisesRegex(PresentationTimingError, 'decoded video frame'):
            representative_frame(io.BytesIO(source), {'frame': 1, 'seconds': .1})
        self.assertTrue(representative_frame(io.BytesIO(source), {'frame': 1, 'seconds': .2}).startswith(b'\x89PNG'))
        self.assertEqual(verify_observation_times(io.BytesIO(source), {1: .2, 2: .3}), {1: .2, 2: .3})
