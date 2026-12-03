"""Read an existing renderer context on its main thread; never create one.

EGL uses only the library already held by PyOpenGL's platform. In particular,
this path never imports OpenGL.GL or loads another GL/OpenGL library.
"""
import ctypes
import importlib
import os
import threading


GL_FIELDS = (("GL_VENDOR", 0x1F00), ("GL_RENDERER", 0x1F01), ("GL_VERSION", 0x1F02))


def _bind(dll, name, result_type, *argument_types):
    # A fresh function wrapper avoids changing argtypes/restype on the shared
    # DLL attribute that PyOpenGL or another caller may already be using.
    return ctypes.CFUNCTYPE(result_type, *argument_types)((name, dll))


def _text(value, label):
    if not value:
        raise RuntimeError("Renderer identity returned a null/empty " + label)
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def read_renderer_identity():
    """Query the current context, without binding, switching, or initializing it."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Renderer identity must be queried on the main context thread")
    backend = os.environ.get("MUJOCO_GL", "").lower()
    if backend == "osmesa":
        gl = importlib.import_module("OpenGL.GL")
        result = {name: _text(gl.glGetString(enum), name) for name, enum in GL_FIELDS}
        result["identity_method"] = "osmesa-pyopengl-current-context"
        return result
    if backend != "egl":
        raise ValueError("Renderer identity supports only explicit MUJOCO_GL=egl or osmesa")

    platform = importlib.import_module("OpenGL.platform")
    egl = platform.PLATFORM.EGL
    if egl is None:
        raise RuntimeError("The active OpenGL platform has no loaded EGL library")
    get_context = _bind(egl, "eglGetCurrentContext", ctypes.c_void_p)
    get_display = _bind(egl, "eglGetCurrentDisplay", ctypes.c_void_p)
    get_proc = _bind(egl, "eglGetProcAddress", ctypes.c_void_p, ctypes.c_char_p)
    query = _bind(egl, "eglQueryString", ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)
    if not get_context():
        raise RuntimeError("No current EGL context on this thread")
    display = get_display()
    if not display:
        raise RuntimeError("No current EGL display on this thread")
    result = {"identity_method": "egl-current-context-proc-address",
              "EGL_VENDOR": _text(query(display, 0x3053), "EGL_VENDOR"),
              "EGL_VERSION": _text(query(display, 0x3054), "EGL_VERSION")}
    address = get_proc(b"glGetString")
    if not address:
        raise RuntimeError("eglGetProcAddress returned a null glGetString address")
    gl_get_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint)(address)
    for name, enum in GL_FIELDS:
        result[name] = _text(gl_get_string(enum), name)
    return result
