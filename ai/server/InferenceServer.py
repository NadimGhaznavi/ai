"""Private HTTP interface to a single inference and its accounting record."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import logging
from pathlib import Path
import signal
from urllib.parse import parse_qs, urlsplit

from ai.constants.DAI import DAI
from ai.constants.DInference import DInference as D
from ai.interface.Pilot import load
from ai.interface.UsageDb import UsageUnavailable

BMFORGE_COMPONENT = {"id": "bmforge.http-server", "spec_version": "0.6.0"}


class Server(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, address, service):
        self.service = service
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = D.READ_TIMEOUT

    def log_message(self, *args):
        # The default logger includes arbitrary request targets.
        pass

    def reply(self, status, document):
        body = json.dumps(document, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def dispatch(self):
        try:
            status, document = self.route()
        except UsageUnavailable:
            logging.error("inference journal unavailable")
            status, document = 503, {"error": "journal_unavailable"}
        except (ValueError, RecursionError):
            status, document = 400, {"error": "invalid_request"}
        self.reply(status, document)

    do_HEAD = do_GET = do_POST = dispatch

    def route(self):
        service = self.server.service
        if self.path == D.HEALTH and self.command in ("GET", "HEAD"):
            try:
                service.journal.health()
            except UsageUnavailable:
                logging.error("inference journal health check failed")
                return 503, {"status": "error", "components": {"http": "ok", "db-server": "error"}}
            return 200, {"status": "ok", "components": {"http": "ok", "db-server": "ok"}}
        url = urlsplit(self.path)
        if url.scheme or url.netloc or url.fragment or url.path not in (D.INFER, D.USAGE):
            return 404, {"error": "unknown_route"}
        if (url.path == D.INFER) != (self.command == "POST"):
            return 405, {"error": "method_not_allowed"}
        headers = self.headers.get_all("Authorization", [])
        app = service.authenticate(headers[0]) if len(headers) == 1 else None
        if not app:
            return 401, {"error": "unauthorized"}
        if url.path == D.USAGE:
            fields = parse_qs(url.query, strict_parsing=True, keep_blank_values=True, max_num_fields=1)
            key = fields.get("transaction_id", [None])[0]
            if fields and (not key or len(key) != 36 or not key.isascii()):
                return 400, {"error": "invalid_query"}
            rows = service.usage(app, key)
            if key and not rows:
                return 404, {"error": "not_found"}
            return 200, {"transactions": rows}
        if url.query or "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers:
            return 400, {"error": "invalid_request"}
        if self.headers.get_content_type() != "application/json":
            return 415, {"error": "expected_json"}
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            return 400, {"error": "invalid_length"}
        size = int(lengths[0])
        if size > D.MAX_BODY:
            return 413, {"error": "too_large"}
        raw = self.rfile.read(size)
        if len(raw) != size:
            return 400, {"error": "short_body"}
        data = json.loads(raw.decode())
        if (not isinstance(data, dict) or set(data) != {"prompt"}
                or not isinstance(data["prompt"], str) or not data["prompt"].strip()):
            return 400, {"error": "invalid_prompt"}
        result = service.ask(app, data["prompt"])
        if result.get("error") == "accounting_unconfirmed":
            return 503, result
        return (502 if "error" in result else 200), result


def main():
    parser = argparse.ArgumentParser()
    _, host, port = DAI.CMDB_NETWORK[0]
    parser.add_argument("--host", type=IPv4Address, default=host)
    parser.add_argument("--port", type=int, default=port)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    try:
        service = load(args.config)
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        parser.error("invalid configuration or unreadable credentials")
    with Server((str(args.host), args.port), service) as server:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
