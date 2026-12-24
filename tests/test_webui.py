import io
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
