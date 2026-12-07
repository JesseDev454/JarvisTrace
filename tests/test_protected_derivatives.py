import hashlib
from io import BytesIO

from PIL import Image
import pytest


def test_webp_preserves_small_crop_and_rejects_outside():
    from src.protected_derivatives import encode_image

    image = Image.new('RGB', (1920, 1080), (38, 79, 100))
    encoded = encode_image(image, 'crop', [1894.2, 1068.1, 1920, 1080])
    decoded = Image.open(BytesIO(encoded))
    assert decoded.format == 'WEBP'
    assert decoded.size == (26, 12)
    with pytest.raises(ValueError, match='bounds'):
        encode_image(image, 'crop', [1890, 1068, 1921, 1080])


def test_image_integrity_and_same_timestamp():
    from src.protected_derivatives import validated_bytes

    body = b'protected'
    row = dict(body=body, body_sha256=hashlib.sha256(body).hexdigest(), presentation_seconds=1.25,
               observation={'frame': 42, 'seconds': 1.25, 'box': [1, 2, 3, 4]})
    assert validated_bytes(row, row['observation']) == body
    assert validated_bytes(row, {**row['observation'], 'seconds': 1.3}) is None
    assert validated_bytes({**row, 'body': b'corrupt'}, row['observation']) is None



@pytest.mark.parametrize('vfr', [False, True], ids=['cfr', 'vfr'])
def test_generated_crop_follows_independently_probed_presentation_time(tmp_path, vfr):
    import json
    import subprocess
    from PIL import ImageChops, ImageStat
    from src.protected_derivatives import generate
    from src.playback_timing import media_executable

    recording = tmp_path / 'source.mp4'
    vf = r'setpts=if(lt(N\,4)\,N\,N+3)/(10*TB)' if vfr else 'null'
    subprocess.run([media_executable('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i',
                    'testsrc2=size=160x90:rate=10:duration=1', '-vf', vf,
                    '-fps_mode', 'vfr', '-c:v', 'libx264', '-threads', '1', str(recording)], check=True)
    probe = subprocess.check_output([media_executable('ffprobe'), '-v', 'error', '-show_frames',
                                     '-select_streams', 'v:0', '-show_entries', 'frame=best_effort_timestamp_time',
                                     '-of', 'json', str(recording)])
    times = [float(frame['best_effort_timestamp_time']) for frame in json.loads(probe)['frames']]
    assert times[4] == (.7 if vfr else .4)
    box = [141, 72, 160, 90]
    history = {'verified-track': {'representative': dict(frame=4, seconds=times[4], box=box)},
               'wrong-time': {'representative': dict(frame=4, seconds=times[4]-.03, box=box)}}
    rows = generate(recording, 1.3, history)
    crops = [row for row in rows if row['kind'] == 'crop']
    assert [row['slot'] for row in crops] == ['verified-track']
    assert crops[0]['presentation_seconds'] == pytest.approx(times[4], abs=.001)
    actual = Image.open(BytesIO(crops[0]['body'])).convert('RGB')
    independently = subprocess.check_output([
        media_executable('ffmpeg'), '-v', 'error', '-i', str(recording), '-vf', r'select=eq(n\,4)',
        '-frames:v', '1', '-c:v', 'png', '-threads', '1', '-f', 'image2pipe', '-',
    ])
    original = Image.open(BytesIO(independently)).convert('RGB').crop(box)
    assert actual.size == original.size
    assert max(ImageStat.Stat(ImageChops.difference(actual, original)).mean) < 15
