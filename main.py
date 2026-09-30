import json
from email.parser import BytesParser
from email.policy import default
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlsplit


HOST = "127.0.0.1"
PORT = 8000
PROJECT_ROOT = Path(__file__).resolve().parent


class FrontendHandler(SimpleHTTPRequestHandler):
	fingerprints = []
	files = {}

	def _send_json(self, status, payload) -> None:
		body = json.dumps(payload).encode("utf-8")
		self.send_response(status)
		self.send_header("Content-Type", "application/json")
		self.send_header("Content-Length", str(len(body)))
		self.end_headers()
		self.wfile.write(body)

	def _read_json(self):
		length = int(self.headers.get("Content-Length", "0"))
		return json.loads(self.rfile.read(length))

	def _read_upload(self):
		length = int(self.headers.get("Content-Length", "0"))
		content_type = self.headers.get("Content-Type", "")
		body = self.rfile.read(length)
		message = BytesParser(policy=default).parsebytes(
			f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
			+ body
		)
		for part in message.walk():
			if (
				part.get_content_disposition() == "form-data"
				and part.get_param("name", header="content-disposition") == "file"
			):
				return part.get_filename(), part.get_payload(decode=True) or b""
		return None, None

	def do_GET(self) -> None:
		path = urlsplit(self.path).path
		if path == "/api/health":
			self._send_json(200, {"status": "ok"})
			return
		if path == "/api/database":
			self._send_json(200, {"fingerprints": self.fingerprints})
			return
		file_prefix = "/api/database/files/"
		if path.startswith(file_prefix):
			filename = Path(unquote(path[len(file_prefix):])).name
			content = self.files.get(filename)
			if content is None:
				self.send_error(404)
				return
			content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
			self.send_response(200)
			self.send_header("Content-Type", content_type)
			self.send_header("Content-Disposition", f'inline; filename="{filename.replace(chr(34), "")}"')
			self.send_header("Content-Length", str(len(content)))
			self.end_headers()
			self.wfile.write(content)
			return
		super().do_GET()

	def do_POST(self) -> None:
		path = urlsplit(self.path).path
		if path == "/api/database":
			request = self._read_json()
			fingerprint = str(request.get("fingerprint", "")).strip()
			if not fingerprint:
				self._send_json(400, {"error": "Fingerprint cannot be empty."})
				return
			self.fingerprints.append(fingerprint)
			self._send_json(201, {"fingerprint": fingerprint})
			return

		if path == "/api/database/upload":
			filename, content = self._read_upload()
			if not filename or content is None:
				self._send_json(400, {"error": "Uploaded file cannot be empty."})
				return
			filename = Path(filename).name
			self.files[filename] = content
			self.fingerprints.append(filename)
			self._send_json(201, {
				"fingerprint": filename,
				"filename": filename,
				"size": len(content)
			})
			return

		self.send_error(404)

	def do_DELETE(self) -> None:
		if urlsplit(self.path).path != "/api/database":
			self.send_error(404)
			return
		request = self._read_json()
		fingerprint = str(request.get("fingerprint", "")).strip()
		if fingerprint not in self.fingerprints:
			self._send_json(404, {"error": "Fingerprint was not found."})
			return
		self.fingerprints.remove(fingerprint)
		if fingerprint not in self.fingerprints:
			self.files.pop(fingerprint, None)
		self._send_json(200, {"deleted": True})


def main() -> None:
	request_handler = partial(FrontendHandler, directory=PROJECT_ROOT)
	server = ThreadingHTTPServer((HOST, PORT), request_handler)
	print(f"Serving the frontend at http://{HOST}:{PORT}")
	try:
		server.serve_forever()
	except KeyboardInterrupt:
		pass
	finally:
		server.server_close()


if __name__ == "__main__":
	main()
