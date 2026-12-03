"""Train/eval image gap for GR00T: training frames are native 256x256 (LIBERO corpus, RoboCasa365 mp4); the runners send
resize_with_pad(frame, 224, 224) (pi0.5 protocol). Both go through GR00T N1.6's own eval transform
(build_image_transformations_albumentations with the processor settings shortest_image_edge 256, crop_fraction 0.95).
Stage 1 (policy runtime, h5py): dump LIBERO corpus frames. Stage 2 (GR00T venv): RoboCasa mp4 frames + the comparison."""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import glob, json, sys
import numpy as np
if sys.argv[1] == 'dump':
    import h5py
    frames = []
    for f in sorted(glob.glob(('$CVLA_ROOT/datasets/libero_context_regenerated/20260920-v1/episodes/*.h5').replace("$CVLA_ROOT", CVLA_ROOT)))[:8]:
        with h5py.File(f, 'r') as h:
            img = h['image']
            for i in (0, img.shape[0] // 2, img.shape[0] - 1):
                frames += [img[i, 0], img[i, 1]]
    np.save(sys.argv[2], np.stack(frames))
    sys.exit(0)
sys.path.insert(0, '/tmp/context-vla-openpi-215abfb/packages/openpi-client/src')
from openpi_client import image_tools
from gr00t.model.gr00t_n1d6.image_augmentations import build_image_transformations_albumentations
import av
_, ev = build_image_transformations_albumentations(None, None, None, None, 256, 0.95)

def t(x):
    return ev(image=np.ascontiguousarray(x))['image'].astype(np.float64)

def stats(frames):
    rows = []
    for x in frames:
        y = image_tools.convert_to_uint8(image_tools.resize_with_pad(x, 224, 224))
        a, b = t(x), t(y)
        m = np.mean((a - b) ** 2)
        rows.append((10 * np.log10(255 ** 2 / m) if m else 99.0, float(np.abs(a - b).mean())))
    return {'frames': len(rows), 'source_shape': list(frames[0].shape), 'psnr_db_mean': round(float(np.mean([r[0] for r in rows])), 2),
            'psnr_db_min': round(float(np.min([r[0] for r in rows])), 2),
            'mean_abs_diff_0_255': round(float(np.mean([r[1] for r in rows])), 3)}

out = {'libero_corpus': stats(np.load(sys.argv[2]))}
rc = []
for f in sorted(glob.glob(('$CVLA_ROOT/datasets/robocasa365-sample/v1.0/target/composite/*/*/lerobot/videos/chunk-000/observation.images.*/episode_000000.mp4').replace("$CVLA_ROOT", CVLA_ROOT)))[:9]:
    c = av.open(f)
    for k, fr in enumerate(c.decode(video=0)):
        if k in (0, 60, 120):
            rc.append(fr.to_ndarray(format='rgb24'))
        if k > 120:
            break
    c.close()
out['robocasa365_mp4'] = stats(rc)
# reference point: the same frames JPEG q95 round-tripped (a degradation the pi0.5 pipeline accepted for RoboMME)
import cv2
from PIL import Image
import io
def jpeg(x):
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return np.asarray(Image.open(io.BytesIO(buf.tobytes())).convert('RGB'))
ref = [(t(x), t(jpeg(x))) for x in np.load(sys.argv[2])]
out['reference_jpeg_q95_libero'] = {'psnr_db_mean': round(float(np.mean([10 * np.log10(255 ** 2 / np.mean((a - b) ** 2)) for a, b in ref])), 2)}
print('RESULT ' + json.dumps(out))
