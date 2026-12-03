"""ctypes ABI tests with native callbacks; no OpenGL, GPU, or contexts needed."""
import ctypes
import os
import threading
import types
import unittest
from unittest import mock

import renderer_identity as identity


class RendererIdentityTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"MUJOCO_GL": "egl"})
        env.start()
        self.addCleanup(env.stop)
        self.context = 0x12345678ABC if ctypes.sizeof(ctypes.c_void_p) == 8 else 0x12345678
        self.display = self.context + 16
        self.seen_gl, self.seen_query, self.seen_proc = [], [], []
        self.buffers = {enum: ctypes.create_string_buffer(text) for enum, text in (
            (0x1F00, b"NVIDIA Corporation"), (0x1F01, b"NVIDIA fixture GPU"),
            (0x1F02, b"4.6 fixture"), (0x3053, b"NVIDIA"), (0x3054, b"1.5"))}
        self.null_enum = None
        def gl_string(enum):
            self.seen_gl.append(enum)
            return None if enum == self.null_enum else ctypes.addressof(self.buffers[enum])
        def query(display, enum):
            self.seen_query.append((display, enum))
            return None if enum == self.null_enum else ctypes.addressof(self.buffers[enum])
        self.gl_callback = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint)(gl_string)
        self.gl_address = ctypes.cast(self.gl_callback, ctypes.c_void_p).value
        def get_proc(name):
            self.seen_proc.append(name)
            return self.gl_address
        self.callbacks = {
            "eglGetCurrentContext": ctypes.CFUNCTYPE(ctypes.c_void_p)(lambda: self.context),
            "eglGetCurrentDisplay": ctypes.CFUNCTYPE(ctypes.c_void_p)(lambda: self.display),
            "eglGetProcAddress": ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p)(get_proc),
            "eglQueryString": ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)(query),
        }
        self.expected = {
            "eglGetCurrentContext": (ctypes.c_void_p,),
            "eglGetCurrentDisplay": (ctypes.c_void_p,),
            "eglGetProcAddress": (ctypes.c_void_p, ctypes.c_char_p),
            "eglQueryString": (ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int),
        }
        self.dll = object()
        def bind(dll, name, result, *arguments):
            self.assertIs(dll, self.dll)
            self.assertEqual((result,) + arguments, self.expected[name])
            address = ctypes.cast(self.callbacks[name], ctypes.c_void_p).value
            return ctypes.CFUNCTYPE(result, *arguments)(address)
        def import_module(name):
            self.assertEqual(name, "OpenGL.platform", "EGL must never import OpenGL.GL")
            return types.SimpleNamespace(PLATFORM=types.SimpleNamespace(EGL=self.dll))
        binding = mock.patch.object(identity, "_bind", side_effect=bind)
        importing = mock.patch.object(identity.importlib, "import_module", side_effect=import_module)
        self.bind = binding.start()
        self.importing = importing.start()
        self.addCleanup(binding.stop)
        self.addCleanup(importing.stop)

    def test_full_width_current_context_display_and_proc_address(self):
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertGreater(self.gl_address, 2 ** 32)
            self.assertGreater(self.display, 2 ** 32)
        result = identity.read_renderer_identity()
        self.assertEqual(result["GL_VENDOR"], "NVIDIA Corporation")
        self.assertEqual(result["GL_RENDERER"], "NVIDIA fixture GPU")
        self.assertEqual(result["GL_VERSION"], "4.6 fixture")
        self.assertEqual(result["EGL_VENDOR"], "NVIDIA")
        self.assertEqual(result["EGL_VERSION"], "1.5")
        self.assertEqual(result["identity_method"], "egl-current-context-proc-address")
        self.assertEqual(self.seen_gl, [0x1F00, 0x1F01, 0x1F02])
        self.assertEqual(self.seen_query, [(self.display, 0x3053), (self.display, 0x3054)])
        self.assertEqual(self.seen_proc, [b"glGetString"])
        self.importing.assert_called_once_with("OpenGL.platform")

    def test_null_context_display_and_proc_refused(self):
        for field in ("context", "display", "gl_address"):
            previous = getattr(self, field)
            setattr(self, field, None)
            with self.assertRaises(RuntimeError):
                identity.read_renderer_identity()
            setattr(self, field, previous)
        self.assertEqual(self.seen_gl, [])

    def test_null_egl_and_gl_strings_refused(self):
        for enum in (0x3053, 0x3054, 0x1F00, 0x1F01, 0x1F02):
            self.null_enum = enum
            with self.assertRaisesRegex(RuntimeError, "null/empty"):
                identity.read_renderer_identity()

    def test_non_main_thread_and_unsupported_backend_fail_before_import(self):
        errors = []
        def run():
            try:
                identity.read_renderer_identity()
            except Exception as error:
                errors.append(error)
        thread = threading.Thread(target=run)
        thread.start()
        thread.join(2)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)
        for backend in ("", "glfw", "vulkan"):
            with mock.patch.dict(os.environ, {"MUJOCO_GL": backend}):
                with self.assertRaises(ValueError):
                    identity.read_renderer_identity()
        self.importing.assert_not_called()

    def test_osmesa_is_the_only_branch_importing_gl(self):
        gl = types.SimpleNamespace(glGetString=lambda enum: self.buffers[enum].value)
        self.importing.side_effect = lambda name: gl if name == "OpenGL.GL" else self.fail(name)
        with mock.patch.dict(os.environ, {"MUJOCO_GL": "osmesa"}):
            result = identity.read_renderer_identity()
        self.assertEqual(result["identity_method"], "osmesa-pyopengl-current-context")
        self.assertEqual(result["GL_VENDOR"], "NVIDIA Corporation")
        self.bind.assert_not_called()


class PrivateBindingTests(unittest.TestCase):
    def test_private_function_wrapper_does_not_mutate_shared_dll_function(self):
        dll = types.SimpleNamespace(eglGetCurrentContext=types.SimpleNamespace(restype="untouched", argtypes="untouched"))
        with mock.patch.object(identity.ctypes, "CFUNCTYPE") as prototype:
            function = identity._bind(dll, "eglGetCurrentContext", ctypes.c_void_p)
            prototype.assert_called_once_with(ctypes.c_void_p)
            prototype.return_value.assert_called_once_with(("eglGetCurrentContext", dll))
            self.assertIs(function, prototype.return_value.return_value)
        self.assertEqual(dll.eglGetCurrentContext.restype, "untouched")
        self.assertEqual(dll.eglGetCurrentContext.argtypes, "untouched")


if __name__ == "__main__":
    unittest.main()
