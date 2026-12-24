import io
import subprocess
import tempfile
import unittest
from unittest import mock

import webui
from webui import parse_multipart, validate_uploads


class WebUploadTests(unittest.TestCase):
    def _multipart(self, directory, parts):
        boundary = "dfl-test-boundary"
        body = bytearray()
        for name, filename, content in parts:
            body.extend(("--%s\r\n" % boundary).encode("ascii"))
            if filename is None:
                body.extend(('Content-Disposition: form-data; name="%s"\r\n\r\n' % name).encode("ascii"))
            else:
                body.extend(
                    ('Content-Disposition: form-data; name="%s"; filename="%s"\r\n' % (name, filename)).encode("ascii")
                )
                body.extend(b"Content-Type: application/octet-stream\r\n")
                body.extend(b"\r\n")
            body.extend(content)
            body.extend(b"\r\n")
        body.extend(("--%s--\r\n" % boundary).encode("ascii"))
        return parse_multipart(
            io.BytesIO(body),
            len(body),
            "multipart/form-data; boundary=%s" % boundary,
            directory,
        )

    def test_parse_and_validate_source_and_target_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            files, fields = self._multipart(
                temp_dir,
                [
                    ("source", "source.jpg", b"source-image"),
                    ("target", "target.png", b"target-image"),
                    ("iterations", None, b"10000"),
                ],
            )

            source_files, target_file = validate_uploads(files)
            self.assertEqual(len(source_files), 1)
            self.assertEqual(target_file["path"].suffix, ".png")
            self.assertEqual(source_files[0]["path"].read_bytes(), b"source-image")
            self.assertEqual(fields["iterations"], "10000")

    def test_rejects_multiple_target_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            files, _ = self._multipart(
                temp_dir,
                [
                    ("source", "source.jpg", b"source-image"),
                    ("target", "target.jpg", b"target-one"),
                    ("target", "other.jpg", b"target-two"),
                ],
            )
            with self.assertRaisesRegex(ValueError, "exactly one target"):
                validate_uploads(files)

    def test_rejects_unsupported_source_media(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            files, _ = self._multipart(
                temp_dir,
                [
                    ("source", "source.gif", b"source"),
                    ("target", "target.jpg", b"target"),
                ],
            )
            with self.assertRaisesRegex(ValueError, "Source media"):
                validate_uploads(files)

    def test_multipart_content_can_cross_read_buffer_boundary(self):
        payload = b"x" * (64 * 1024 + 17)
        with tempfile.TemporaryDirectory() as temp_dir:
            files, _ = self._multipart(
                temp_dir,
                [
                    ("source", "source.jpg", payload),
                    ("target", "target.jpg", b"target-image"),
                ],
            )
            self.assertEqual(files[0]["path"].read_bytes(), payload)

    def test_command_installs_missing_dependency_and_retries(self):
        class FakeProcess:
            def __init__(self, return_code, output):
                self.stdout = io.StringIO(output)
                self.return_code = return_code

            def wait(self):
                return self.return_code

        with mock.patch.object(
            webui.subprocess,
            "Popen",
            side_effect=[
                FakeProcess(1, "ModuleNotFoundError: No module named 'numpy'\n"),
                FakeProcess(0, ""),
            ],
        ) as popen, mock.patch.object(
            webui.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, stdout="installed"),
        ) as install, mock.patch.object(webui, "append_log"), mock.patch.object(
            webui, "update_job"
        ):
            webui._run_command(["extract"], "Extracting faces.")

        self.assertEqual(popen.call_count, 2)
        self.assertEqual(install.call_args[0][0][-1], "numpy")

    def test_unknown_missing_module_is_not_installed(self):
        self.assertIsNone(webui._missing_python_module("No module named 'project_internal'"))

    def test_missing_bundled_ffmpeg_module_maps_to_installable_package(self):
        self.assertEqual(
            webui.PYTHON_PACKAGES[webui._missing_python_module("No module named 'imageio_ffmpeg'")],
            "imageio-ffmpeg",
        )

    def test_missing_pillow_module_maps_to_installable_package(self):
        self.assertEqual(
            webui.PYTHON_PACKAGES[webui._missing_python_module("No module named 'PIL'")],
            "Pillow",
        )

    def test_libgl_error_selects_headless_opencv(self):
        error = "ImportError: libGL.so.1: cannot open shared object file in cv2"
        self.assertEqual(webui._missing_python_module(error), "cv2")

    def test_opencv_install_replaces_regular_wheel(self):
        with mock.patch.object(
            webui.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, stdout=""),
        ) as run, mock.patch.object(webui, "append_log"), mock.patch.object(webui, "update_job"):
            webui._install_python_package("cv2")

        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0][0][0][-2:], ["-y", "opencv-python"])
        self.assertEqual(run.call_args_list[1][0][0][-1], "opencv-python-headless")


if __name__ == "__main__":
    unittest.main()
