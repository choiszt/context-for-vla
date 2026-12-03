#!/usr/bin/env python3
"""Select the EGL device that is this job's own GPU; run in the Python 3.8 sim env.

MUJOCO_EGL_DEVICE_ID indexes EGL's device list, which need not start with the
GPU the scheduler assigned (nvidia-smi). Wave-1 diagnostic shards co-located
with training rendered at ~2.2 s/step on device 0 while their own GPU sat idle.
Devices are tried in order and the first whose GL device UUID (EXT_memory_object)
equals an assigned GPU UUID is selected, so no GPU beyond the match is touched.
A short clear+readback loop is timed on the selected device. Prints only the
index on stdout; the receipt records the whole probe. Exit 3 when no match.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ['PYOPENGL_PLATFORM'] = 'egl'
from mujoco.egl import egl_ext as EGL  # noqa: E402

EGL_DRM_DEVICE_FILE_EXT = 0x3233
EGL_CUDA_DEVICE_NV = 0x323A
EGL_EXTENSIONS = 0x3055
GL_EXTENSIONS = 0x1F03
GL_RENDERER = 0x1F01
GL_NUM_DEVICE_UUIDS_EXT = 0x9596
GL_DEVICE_UUID_EXT = 0x9597
CONFIG = (EGL.EGL_RED_SIZE, 8, EGL.EGL_GREEN_SIZE, 8, EGL.EGL_BLUE_SIZE, 8, EGL.EGL_ALPHA_SIZE, 8,
          EGL.EGL_DEPTH_SIZE, 24, EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT,
          EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT, EGL.EGL_NONE)


def proc(name, restype, *argtypes):
    address = EGL.eglGetProcAddress(name)
    if not address:
        return None
    return ctypes.CFUNCTYPE(restype, *argtypes)(address)


def assigned_gpus():
    out = subprocess.run(['nvidia-smi', '--query-gpu=uuid,pci.bus_id', '--format=csv,noheader'],
                         capture_output=True, text=True, check=True, timeout=30).stdout
    return [dict(zip(('uuid', 'pci_bus_id'), [x.strip() for x in line.split(',')])) for line in out.splitlines() if line.strip()]


def device_attributes(device):
    record = {}
    query_string = proc('eglQueryDeviceStringEXT', ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)
    query_attrib = proc('eglQueryDeviceAttribEXT', ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t))
    handle = ctypes.cast(device, ctypes.c_void_p)
    if query_string:
        for key, enum in (('extensions', EGL_EXTENSIONS), ('drm_device_file', EGL_DRM_DEVICE_FILE_EXT)):
            value = query_string(handle, enum)
            record[key] = value.decode() if value else None
    if query_attrib:
        value = ctypes.c_ssize_t(-1)
        record['cuda_device'] = int(value.value) if query_attrib(handle, EGL_CUDA_DEVICE_NV, ctypes.byref(value)) else None
    EGL.eglGetError()  # clear any error left by an unsupported query
    return record


def probe(device, time_readback):
    display = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, device, None)
    if display == EGL.EGL_NO_DISPLAY:
        return {'status': 'no_display'}
    if not EGL.eglInitialize(display, None, None):
        return {'status': 'initialize_failed'}
    record = {}
    context = surface = None
    try:
        config, count = EGL.EGLConfig(), EGL.EGLint()
        if not EGL.eglChooseConfig(display, CONFIG, ctypes.byref(config), 1, ctypes.byref(count)) or count.value < 1:
            record['status'] = 'no_config'
            return record
        surface = EGL.eglCreatePbufferSurface(display, config, (EGL.EGL_WIDTH, 256, EGL.EGL_HEIGHT, 256, EGL.EGL_NONE))
        EGL.eglBindAPI(EGL.EGL_OPENGL_API)
        context = EGL.eglCreateContext(display, config, EGL.EGL_NO_CONTEXT, None)
        if context == EGL.EGL_NO_CONTEXT or not EGL.eglMakeCurrent(display, surface, surface, context):
            record['status'] = 'context_failed'
            return record
        get_string = proc('glGetString', ctypes.c_char_p, ctypes.c_uint)
        get_integer = proc('glGetIntegerv', None, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
        record['gl_renderer'] = get_string(GL_RENDERER).decode()
        extensions = (get_string(GL_EXTENSIONS) or b'').decode().split()
        record['gl_ext_memory_object'] = 'GL_EXT_memory_object' in extensions
        uuids = []
        get_uuid = proc('glGetUnsignedBytei_vEXT', None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_ubyte))
        if record['gl_ext_memory_object'] and get_uuid and get_integer:
            count_uuids = ctypes.c_int(0)
            get_integer(GL_NUM_DEVICE_UUIDS_EXT, ctypes.byref(count_uuids))
            for index in range(max(count_uuids.value, 0)):
                raw = (ctypes.c_ubyte * 16)()
                get_uuid(GL_DEVICE_UUID_EXT, index, raw)
                h = bytes(raw).hex()
                uuids.append('GPU-%s-%s-%s-%s-%s' % (h[:8], h[8:12], h[12:16], h[16:20], h[20:]))
        record['gl_device_uuids'] = uuids
        if time_readback:
            clear = proc('glClear', None, ctypes.c_uint)
            clear_color = proc('glClearColor', None, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float)
            read = proc('glReadPixels', None, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)
            buffer = (ctypes.c_ubyte * (256 * 256 * 3))()
            samples = []
            for i in range(60):
                started = time.perf_counter()
                clear_color(i / 60.0, 0.0, 0.0, 1.0)
                clear(0x4000)
                read(0, 0, 256, 256, 0x1907, 0x1401, ctypes.cast(buffer, ctypes.c_void_p))
                samples.append((time.perf_counter() - started) * 1000)
            samples = sorted(samples[10:])
            record['readback_ms'] = {'median': samples[len(samples) // 2], 'max': samples[-1]}
        record['status'] = 'ok'
        return record
    finally:
        EGL.eglMakeCurrent(display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
        if context not in (None, EGL.EGL_NO_CONTEXT):
            EGL.eglDestroyContext(display, context)
        if surface is not None:
            EGL.eglDestroySurface(display, surface)
        EGL.eglTerminate(display)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--gpu-uuid', default='', help='Match only this assigned GPU (the render GPU); default any assigned GPU')
    a = p.parse_args()
    gpus = assigned_gpus()
    wanted = {g['uuid'].lower() for g in gpus}
    if a.gpu_uuid:
        if a.gpu_uuid.lower() not in wanted:
            raise ValueError('Requested render GPU is not assigned to this job: ' + a.gpu_uuid)
        wanted = {a.gpu_uuid.lower()}
    devices = EGL.eglQueryDevicesEXT()
    receipt = {'at_unix': time.time(), 'assigned_gpus': gpus, 'wanted_uuids': sorted(wanted), 'egl_device_count': len(devices),
               'previous_MUJOCO_EGL_DEVICE_ID': os.environ.get('MUJOCO_EGL_DEVICE_ID'),
               'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
               'NVIDIA_VISIBLE_DEVICES': os.environ.get('NVIDIA_VISIBLE_DEVICES'), 'devices': []}
    selected, status = None, 'no_matching_device'
    for index, device in enumerate(devices):
        entry = {'index': index}
        try:
            entry.update(device_attributes(device))
            entry.update(probe(device, time_readback=False))
        except Exception as error:  # record and keep looking; a probe bug must not hide the enumeration
            entry.update(status='probe_error', error=repr(error))
        entry['matches_assigned'] = bool(wanted & {u.lower() for u in entry.get('gl_device_uuids', [])})
        receipt['devices'].append(entry)
        if entry['matches_assigned']:
            selected, status = index, 'selected_by_uuid'
            try:
                entry['readback_ms'] = probe(device, time_readback=True).get('readback_ms')
            except Exception as error:
                entry['readback_error'] = repr(error)
            break
    if selected is None and len(devices) == 1 and len(gpus) == 1:
        # Only one EGL device exists, so it can only be this container's GPU; identity stays unverified.
        selected, status = 0, 'single_device_unverified'
    receipt['selected_index'] = selected
    receipt['status'] = status
    a.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
    print('EGL_DEVICE_SELECT ' + json.dumps({k: receipt[k] for k in ('status', 'selected_index', 'egl_device_count')}),
          file=sys.stderr, flush=True)
    if selected is None:
        return 3
    print(selected)
    return 0


if __name__ == '__main__':
    sys.exit(main())
