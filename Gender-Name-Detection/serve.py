from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import os
import joblib
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))


def normalize_name(name):
    return name.strip().lower()


class GenderNameHandler(BaseHTTPRequestHandler):
    def send_json(self, data, status=200):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def send_file(self, path, content_type="text/html"):
        try:
            with open(path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except FileNotFoundError:
            self.send_error(404, "File not found")

    def do_GET(self):
        if self.path in ["/", "/index.html"]:
            self.send_file(os.path.join(ROOT, "index.html"), "text/html")
            return

        file_path = os.path.join(ROOT, self.path.lstrip("/"))
        if os.path.commonpath([ROOT, os.path.abspath(file_path)]) != ROOT:
            self.send_error(403, "Forbidden")
            return

        content_type = "application/octet-stream"
        if self.path.endswith(".js"):
            content_type = "application/javascript"
        elif self.path.endswith(".css"):
            content_type = "text/css"
        elif self.path.endswith(".html"):
            content_type = "text/html"
        elif self.path.endswith(".json"):
            content_type = "application/json"

        self.send_file(file_path, content_type)

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404, "Not found")
            return

        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")

        try:
            payload = json.loads(body)
            name = payload.get("name", "").strip()
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        if not name:
            self.send_error(400, "Name is required")
            return

        normalized = normalize_name(name)
        label = self.dataset_map.get(normalized)

        if label is None:
            X = self.vectorizer.transform([name])
            pred = self.classifier.predict(X)
            label = self.label_encoder.inverse_transform(pred)[0]

        self.send_json({"name": name, "gender": label})

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    os.chdir(ROOT)
    data = joblib.load("models/model.joblib")
    classifier = data["model"]
    vectorizer = data["vectorizer"]
    label_encoder = data["label_encoder"]

    df = pd.read_csv("dataset/names_dataset.csv")
    dataset_map = {
        normalize_name(name): str(gender).strip()
        for name, gender in zip(df["Name"], df["Gender"])
        if isinstance(name, str)
    }

    GenderNameHandler.dataset_map = dataset_map
    GenderNameHandler.classifier = classifier
    GenderNameHandler.vectorizer = vectorizer
    GenderNameHandler.label_encoder = label_encoder

    port = 8000
    server = HTTPServer(("localhost", port), GenderNameHandler)
    print(f"Serving HTTP on http://localhost:{port} (press CTRL+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
