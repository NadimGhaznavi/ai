"""Loopback fixture for installed clients and both providers."""
from contextlib import contextmanager
import json
from threading import Thread
from unittest.mock import Mock

from ai.activity.Inference import Inference
from ai.server.InferenceServer import Server


@contextmanager
def listener(journal):
    clients = {"ai": "a"*40, "second": "b"*40}
    with Server(("127.0.0.1", 0), Inference(journal, clients)) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join(3)


def configure(home, address):
    config = home / ".config/ai/nextrel/accounting.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    key = home / "caller"
    key.write_text("a"*40)
    config.write_text(json.dumps({"endpoint": "http://%s:%d" % address, "key_file": str(key)}))
    return config


def serve_accounting(case):
    case.journal = Mock()
    server = listener(case.journal)
    address = server.__enter__()
    case.addCleanup(server.__exit__, None, None, None)
    case.accounting = configure(case.home, address)
