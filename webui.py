import argparse
import json
import mimetypes
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
MAX_SOURCE_IMAGES = 50
TRAINING_ITERATIONS = 10000

PYTHON_PACKAGES = {
    "colorama": "colorama",
    "cv2": "opencv-python-headless",
    "ffmpeg": "ffmpeg-python",
    "h5py": "h5py",
    "imageio_ffmpeg": "imageio-ffmpeg",
    "numexpr": "numexpr",
    "numpy": "numpy",
    "PIL": "Pillow",
    "PyQt5": "PyQt5",
    "scipy": "scipy",
    "skimage": "scikit-image",
    "tensorflow": "tensorflow",
    "tf2onnx": "tf2onnx",
    "tqdm": "tqdm",
}

JOB_LOCK = threading.Lock()
JOB = {
    "status": "idle",
    "message": "Choose source and target media to begin.",
    "logs": "",
    "iteration": 0,
    "download_name": None,
    "work_dir": None,
}

PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DeepFaceLab local studio</title>
  <style>
    :root { color-scheme: light; font: 16px/1.5 system-ui, sans-serif; color: #20232a; background: #f3f5f8; }
    body { max-width: 760px; margin: 48px auto; padding: 0 20px; }
    main { background: white; border: 1px solid #dce1e8; border-radius: 14px; padding: 28px; box-shadow: 0 8px 28px #1826400d; }
    h1 { margin: 0 0 8px; font-size: 1.7rem; }
    p { color: #596273; }
    label { display: block; margin: 22px 0 8px; font-weight: 650; }
    input[type=file] { display: block; width: 100%; box-sizing: border-box; padding: 12px; border: 1px solid #cbd2dc; border-radius: 8px; background: #fbfcfe; }
    button, .download { display: inline-block; margin-top: 22px; padding: 11px 18px; border: 0; border-radius: 8px; background: #315fe8; color: white; font: inherit; font-weight: 650; text-decoration: none; cursor: pointer; }
    button:disabled { cursor: wait; opacity: .6; }
    #status { margin-top: 24px; padding: 14px; border-radius: 8px; background: #f3f5f8; white-space: pre-wrap; overflow-wrap: anywhere; }
    #logs { max-height: 220px; overflow: auto; color: #596273; font: 12px/1.45 ui-monospace, monospace; }
    .note { font-size: .9rem; }
    .warning { border-left: 3px solid #e0a000; padding-left: 12px; }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <main>
    <h1>DeepFaceLab local studio</h1>
    <p>Upload source-face media and a target photo or video. The app extracts faces, trains a Quick96 model for 10,000 iterations, and creates the swapped output.</p>
    <p class="note warning">Use media you have permission to edit. Training is compute-intensive; 10,000 iterations are a quick first run, not a promise of good results. Clear source and target faces work best. Source videos are sampled at 1 frame per second.</p>
    <form id="job-form">
      <label for="source">Source media (one video or up to 50 photos)</label>
      <input id="source" name="source" type="file" accept="image/jpeg,image/png,video/*" multiple required>
      <label for="target">Target photo or video (one file)</label>
      <input id="target" name="target" type="file" accept="image/jpeg,image/png,video/*" required>
      <button id="submit" type="submit">Train and create output</button>
    </form>
    <section id="status" aria-live="polite">Choose media to begin.</section>
    <pre id="logs" hidden></pre>
    <a class="download" id="download" href="/api/download" hidden>Download result</a>
  </main>
  <script>
    const form = document.querySelector("#job-form");
    const button = document.querySelector("#submit");
    const statusBox = document.querySelector("#status");
    const logsBox = document.querySelector("#logs");
    const download = document.querySelector("#download");
    let timer;

    function showState(state) {
      statusBox.textContent = state.message +
        (state.iteration ? `\nTraining iteration ${state.iteration} / 10000` : "");
      logsBox.textContent = state.logs || "";
      logsBox.hidden = !state.logs;
      download.hidden = state.status !== "completed";
      button.disabled = state.status === "running";
      if (state.status !== "running" && timer) {
        clearInterval(timer);
        timer = null;
      }
    }

    async function refresh() {
      const response = await fetch("/api/status");
      if (!response.ok) throw new Error("Could not read job status.");
      showState(await response.json());
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      download.hidden = true;
      logsBox.hidden = true;
      statusBox.textContent = "Uploading media…";
      try {
        const response = await fetch("/api/jobs", { method: "POST", body: new FormData(form) });
        const state = await response.json();
        if (!response.ok) throw new Error(state.error || "Could not start the job.");
        showState(state);
        timer = setInterval(() => refresh().catch((error) => {
          statusBox.textContent = error.message;
          clearInterval(timer);
        }), 1500);
      } catch (error) {
        button.disabled = false;
        statusBox.textContent = error.message;
      }
    });

    download.addEventListener("click", () => {
      setTimeout(() => {
        button.disabled = false;
        download.hidden = true;
        statusBox.textContent = "Result downloaded. Start another job when ready.";
        refresh().catch(() => {});
      }, 1000);
    });

    refresh().catch((error) => { statusBox.textContent = error.message; });
  </script>
</body>
</html>
"""


def _write_multipart_part(body, destination, marker):
    buffer = bytearray()
    keep = len(marker) - 1
    while True:
        chunk = body.read(64 * 1024)
        if not chunk:
            raise ValueError("Malformed upload: a multipart field was not closed.")
        buffer.extend(chunk)
        marker_at = buffer.find(marker)
        if marker_at >= 0:
            destination.write(buffer[:marker_at])
            body.seek(body.tell() - len(buffer) + marker_at + len(marker))
            return
        if len(buffer) > keep:
            destination.write(buffer[:-keep])
            del buffer[:-keep]


def parse_multipart(stream, content_length, content_type, output_dir):
    if content_type.split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise ValueError("Expected a multipart form upload.")
    boundary_match = re.search(r'(?:^|;)\s*boundary=(?:"([^"]+)"|([^;\s]+))', content_type)
    if not boundary_match:
        raise ValueError("Expected a multipart form upload.")
    boundary = (boundary_match.group(1) or boundary_match.group(2)).encode("ascii")
    if not boundary or len(boundary) > 200:
        raise ValueError("Invalid multipart boundary.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    fields = {}
    with tempfile.TemporaryFile() as body:
        remaining = content_length
        while remaining:
            chunk = stream.read(min(64 * 1024, remaining))
            if not chunk:
                raise ValueError("Upload ended before all data arrived.")
            body.write(chunk)
            remaining -= len(chunk)

        body.seek(0)
        delimiter = b"--" + boundary
        marker = b"\r\n" + delimiter
        if body.readline().rstrip(b"\r\n") != delimiter:
            raise ValueError("Malformed multipart upload.")

        file_index = 0
        while True:
            headers = {}
            header_size = 0
            while True:
                line = body.readline(8192)
                header_size += len(line)
                if not line or header_size > 32768:
                    raise ValueError("Malformed multipart headers.")
                if line in (b"\r\n", b"\n"):
                    break
                if b":" not in line:
                    raise ValueError("Malformed multipart header.")
                key, value = line.split(b":", 1)
                headers[key.decode("ascii").lower()] = value.decode("utf-8").strip()

            disposition = Message()
            disposition["content-disposition"] = headers.get("content-disposition", "")
            field_name = disposition.get_param("name", header="content-disposition")
            filename = disposition.get_filename()
            if not field_name:
                raise ValueError("Upload is missing a field name.")

            if filename:
                suffix = Path(filename.replace("\\", "/")).suffix.lower()
                destination_path = output_dir / ("upload-%d%s" % (file_index, suffix))
                file_index += 1
                with destination_path.open("wb") as destination:
                    _write_multipart_part(body, destination, marker)
                files.append({
                    "field": field_name,
                    "filename": Path(filename.replace("\\", "/")).name,
                    "path": destination_path,
                })
            else:
                field_data = tempfile.TemporaryFile()
                _write_multipart_part(body, field_data, marker)
                field_data.seek(0)
                fields[field_name] = field_data.read(8192).decode("utf-8")
                field_data.close()

            ending = body.read(2)
            if ending == b"--":
                break
            if ending != b"\r\n":
                raise ValueError("Malformed multipart boundary.")

    return files, fields


def validate_uploads(files):
    if any(item["field"] not in ("source", "target") for item in files):
        raise ValueError("Unexpected uploaded file field.")
    source_files = [item for item in files if item["field"] == "source"]
    target_files = [item for item in files if item["field"] == "target"]
    if not source_files:
        raise ValueError("Choose source-face media.")
    if len(source_files) > MAX_SOURCE_IMAGES:
        raise ValueError("Choose no more than %d source photos." % MAX_SOURCE_IMAGES)
    if len(target_files) != 1:
        raise ValueError("Choose exactly one target photo or video.")

    source_extensions = [item["path"].suffix.lower() for item in source_files]
    if len(source_files) == 1 and source_extensions[0] in VIDEO_EXTENSIONS:
        pass
    elif any(extension not in IMAGE_EXTENSIONS for extension in source_extensions):
        raise ValueError("Source media must be one supported video or a set of JPG/PNG photos.")

    target_extension = target_files[0]["path"].suffix.lower()
    if target_extension not in IMAGE_EXTENSIONS and target_extension not in VIDEO_EXTENSIONS:
        raise ValueError("Target must be a JPG/PNG photo or a supported video.")
    if any(item["path"].stat().st_size == 0 for item in source_files + target_files):
        raise ValueError("An uploaded file is empty.")
    return source_files, target_files[0]


def update_job(**changes):
    with JOB_LOCK:
        JOB.update(changes)


def append_log(line):
    with JOB_LOCK:
        JOB["logs"] = (JOB.get("logs", "") + line)[-6000:]
        match = re.search(r"#(\d{1,})", line)
        if match:
            JOB["iteration"] = int(match.group(1))
            if JOB["status"] == "running":
                JOB["message"] = "Training the Quick96 model."


def _missing_python_module(output):
    if "libGL.so.1" in output and "cv2" in output:
        return "cv2"
    match = re.search(r"No module named ['\"]([^'\"]+)['\"]", output)
    if not match:
        return None
    module = match.group(1).split(".", 1)[0]
    if module not in PYTHON_PACKAGES:
        return None
    return module


def _install_python_package(module):
    package = PYTHON_PACKAGES[module]
    update_job(message="Installing missing Python dependency: %s." % package)
    append_log("Installing missing Python dependency: %s\n" % package)
    if module == "cv2":
        uninstall = subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        if uninstall.stdout:
            for line in uninstall.stdout.splitlines():
                append_log(line + "\n")
        if uninstall.returncode:
            detail = (uninstall.stdout or "").strip()
            raise RuntimeError(
                "Could not replace opencv-python with the headless package (exit code %d). %s"
                % (uninstall.returncode, detail[-3000:])
            )
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", package],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    if result.stdout:
        for line in result.stdout.splitlines():
            append_log(line + "\n")
    if result.returncode:
        detail = (result.stdout or "").strip()
        raise RuntimeError(
            "Could not install missing Python dependency %s (exit code %d). %s"
            % (package, result.returncode, detail[-3000:])
        )


def job_status():
    with JOB_LOCK:
        return {
            "status": JOB["status"],
            "message": JOB["message"],
            "logs": JOB["logs"],
            "iteration": JOB["iteration"],
            "download_name": JOB["download_name"],
        }


def remove_work_dir(work_dir):
    try:
        shutil.rmtree(str(work_dir))
    except FileNotFoundError:
        pass


def _run_command(arguments, stage):
    command = [sys.executable, "-u", str(ROOT / "main.py")] + arguments
    installed_modules = set()
    while True:
        update_job(message=stage)
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        tail = []
        for line in iter(process.stdout.readline, ""):
            tail.append(line)
            if len(tail) > 80:
                del tail[0]
            append_log(line)
        return_code = process.wait()
        if not return_code:
            return

        detail = "".join(tail).strip()
        missing_module = _missing_python_module(detail)
        if missing_module is not None and missing_module not in installed_modules:
            installed_modules.add(missing_module)
            _install_python_package(missing_module)
            continue
        raise RuntimeError("%s failed (exit code %d). %s" % (stage, return_code, detail[-3000:]))


def _prepare_frames(files, destination, stage):
    destination.mkdir(parents=True, exist_ok=True)
    if len(files) == 1 and files[0]["path"].suffix.lower() in VIDEO_EXTENSIONS:
        _run_command(
            [
                "videoed", "extract-video",
                "--input-file", str(files[0]["path"]),
                "--output-dir", str(destination),
                "--output-ext", "jpg",
                "--fps", "1" if stage == "source" else "0",
            ],
            "Extracting %s video frames." % stage,
        )
    else:
        for index, item in enumerate(files, 1):
            suffix = item["path"].suffix.lower()
            shutil.copyfile(item["path"], destination / ("%06d%s" % (index, suffix)))

    if not any(path.is_file() for path in destination.iterdir()):
        raise RuntimeError("No frames were extracted from the %s media." % stage)


def _extract_faces(input_dir, output_dir, stage):
    _run_command(
        [
            "extract",
            "--detector", "s3fd",
            "--input-dir", str(input_dir),
            "--output-dir", str(output_dir),
            "--no-output-debug",
            "--face-type", "full_face",
            "--max-faces-from-image", "1",
            "--image-size", "256",
            "--jpeg-quality", "90",
            "--silent-start",
        ],
        "Finding and aligning %s faces." % stage,
    )
    if not any(output_dir.glob("*.jpg")) and not any(output_dir.glob("*.png")):
        raise RuntimeError("No face was detected in the %s media." % stage)


def _run_job(source_files, target_file, work_dir):
    source_frames = work_dir / "source-frames"
    target_frames = work_dir / "target-frames"
    source_aligned = work_dir / "source-aligned"
    target_aligned = work_dir / "target-aligned"
    model_dir = work_dir / "model"
    merged_dir = work_dir / "merged"
    mask_dir = work_dir / "masks"

    try:
        update_job(status="running", message="Preparing source media.", iteration=0, logs="")
        _prepare_frames(source_files, source_frames, "source")
        _prepare_frames([target_file], target_frames, "target")

        _extract_faces(source_frames, source_aligned, "source")
        _extract_faces(target_frames, target_aligned, "target")

        _run_command(
            [
                "train",
                "--training-data-src-dir", str(source_aligned),
                "--training-data-dst-dir", str(target_aligned),
                "--model-dir", str(model_dir),
                "--model", "Quick96",
                "--force-model-name", "webui",
                "--no-preview",
                "--silent-start",
                "--target-iter", str(TRAINING_ITERATIONS),
                "--stop-at-target",
            ],
            "Training the Quick96 model (10,000 iterations).",
        )
        if not any(model_dir.glob("*_decoder_src.npy")):
            raise RuntimeError("Training did not produce a usable model. Check the log for runtime or GPU errors.")

        _run_command(
            [
                "merge",
                "--input-dir", str(target_frames),
                "--output-dir", str(merged_dir),
                "--output-mask-dir", str(mask_dir),
                "--aligned-dir", str(target_aligned),
                "--model-dir", str(model_dir),
                "--model", "Quick96",
                "--force-model-name", "webui",
                "--no-interactive",
                "--default-settings",
                "--workers", "1",
                "--silent-start",
            ],
            "Creating the swapped output.",
        )

        target_extension = target_file["path"].suffix.lower()
        if target_extension in VIDEO_EXTENSIONS:
            output_path = work_dir / "result.mp4"
            _run_command(
                [
                    "videoed", "video-from-sequence",
                    "--input-dir", str(merged_dir),
                    "--output-file", str(output_path),
                    "--reference-file", str(target_file["path"]),
                    "--ext", "jpg",
                    "--include-audio",
                    "--bitrate", "16",
                ],
                "Rebuilding the target video and preserving its audio.",
            )
            download_name = "deepfacelab-output.mp4"
        else:
            merged_images = [path for path in merged_dir.iterdir() if path.is_file()]
            if not merged_images:
                raise RuntimeError("The merger did not create an output image.")
            output_path = work_dir / ("result" + target_extension)
            shutil.copyfile(merged_images[0], output_path)
            download_name = "deepfacelab-output" + target_extension

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("The output file was not created.")
        update_job(
            status="completed",
            message="Finished. Download your result.",
            download_name=download_name,
            work_dir=str(work_dir),
        )
    except Exception as error:
        message = str(error)
        try:
            remove_work_dir(work_dir)
        except OSError as cleanup_error:
            message += " Temporary files could not be removed: %s" % cleanup_error
        update_job(status="failed", message=message, work_dir=None)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "DFLLocalStudio/1.0"

    def log_message(self, format_string, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), format_string % args))

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, data):
        self._send(status, json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")

    def _is_local_request(self):
        allowed_hosts = {
            "127.0.0.1:%d" % self.server.server_port,
            "localhost:%d" % self.server.server_port,
        }
        if self.headers.get("Host") not in allowed_hosts:
            return False
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        match = re.match(r"^http://([^/]+)$", origin)
        return bool(match and match.group(1) in allowed_hosts)

    def do_GET(self):
        if not self._is_local_request():
            self._send(403, b"Local requests only.", "text/plain; charset=utf-8")
            return
        if self.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self._send_json(200, job_status())
        elif self.path == "/api/download":
            self._download_result()
        else:
            self._send(404, b"Not found.", "text/plain; charset=utf-8")

    def _download_result(self):
        with JOB_LOCK:
            if JOB["status"] != "completed" or not JOB["work_dir"]:
                self._send_json(404, {"error": "No completed result is available."})
                return
            work_dir = Path(JOB["work_dir"])
            output_path = work_dir / ("result" + Path(JOB["download_name"]).suffix)
            download_name = JOB["download_name"]

        if not output_path.is_file():
            self._send_json(404, {"error": "The result file is no longer available."})
            return
        content_type = mimetypes.guess_type(download_name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(output_path.stat().st_size))
        self.send_header("Content-Disposition", 'attachment; filename="%s"' % download_name)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            with output_path.open("rb") as result:
                shutil.copyfileobj(result, self.wfile)
        finally:
            try:
                remove_work_dir(work_dir)
            except OSError as cleanup_error:
                update_job(
                    status="idle",
                    message="Result downloaded, but temporary files could not be removed: %s" % cleanup_error,
                    work_dir=None,
                )
            else:
                update_job(
                    status="idle",
                    message="Choose source and target media to begin.",
                    logs="",
                    iteration=0,
                    download_name=None,
                    work_dir=None,
                )

    def do_POST(self):
        if self.path != "/api/jobs":
            self._send(404, b"Not found.", "text/plain; charset=utf-8")
            return
        if not self._is_local_request():
            self._send_json(403, {"error": "Local requests only."})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid upload size."})
            return
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self._send_json(413, {"error": "Upload must be between 1 byte and 1 GiB."})
            return

        upload_dir = Path(tempfile.mkdtemp(prefix="dfl-webui-"))
        try:
            files, _ = parse_multipart(
                self.rfile,
                content_length,
                self.headers.get("Content-Type", ""),
                upload_dir / "uploads",
            )
            source_files, target_file = validate_uploads(files)
        except (ValueError, OSError) as error:
            message = str(error)
            try:
                remove_work_dir(upload_dir)
            except OSError as cleanup_error:
                message += " Temporary files could not be removed: %s" % cleanup_error
            self._send_json(400, {"error": message})
            return

        with JOB_LOCK:
            busy = JOB["status"] in ("running", "completed")
            if not busy:
                JOB.update({
                    "status": "running",
                    "message": "Starting the workflow.",
                    "logs": "",
                    "iteration": 0,
                    "download_name": None,
                    "work_dir": None,
                })
        if busy:
            try:
                remove_work_dir(upload_dir)
            except OSError as cleanup_error:
                self._send_json(500, {"error": "Could not remove temporary upload files: %s" % cleanup_error})
                return
            self._send_json(409, {"error": "Finish or download the current job before starting another."})
            return

        worker = threading.Thread(
            target=_run_job,
            args=(source_files, target_file, upload_dir),
            daemon=True,
        )
        worker.start()
        self._send_json(202, job_status())


def main():
    parser = argparse.ArgumentParser(description="Run the local DeepFaceLab upload studio.")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=int(os.environ.get("DFL_WEBUI_PORT", "3000")))
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        parser.error("The web UI only binds to localhost.")
    if args.port < 1 or args.port > 65535:
        parser.error("Port must be between 1 and 65535.")

    server = ThreadingHTTPServer((args.host, args.port), RequestHandler)
    print("DeepFaceLab local studio: http://%s:%d" % (args.host, args.port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local studio.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
