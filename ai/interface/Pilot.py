"""Private pilot configuration. Server-side application names select provider tokens."""
import json
from pathlib import Path
import re

from ai.activity.Inference import Inference
from ai.interface.Astra import Astra
from ai.interface.UsageDb import UsageDb


def load(path):
    config = json.loads(path.read_text())
    db = config["database"]
    settings = dict(host="db.lab.osoyalce.com", port=3306, user=db["user"],
                    database=db["database"], password=Path(db["password_file"]).read_text().rstrip("\n"),
                    connect_timeout=5, read_timeout=5, write_timeout=5)
    if "unix_socket" in db:
        if "ssl_ca" in db or not Path(db["unix_socket"]).is_absolute():
            raise ValueError("invalid_socket")
        settings.update(host="localhost", unix_socket=db["unix_socket"])
    else:
        if not Path(db["ssl_ca"]).is_absolute():
            raise ValueError("invalid_ca")
        settings["ssl_ca"] = db["ssl_ca"]
    clients = {}
    keys = set()
    for name, files in config["applications"].items():
        key = Path(files["key_file"]).read_text().strip()
        token = Path(files["access_token_file"])
        if (not re.fullmatch(r"[a-z][a-z0-9-]{0,39}", name)
                or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", key)
                or key in keys or not token.is_file()):
            raise ValueError("invalid_application")
        keys.add(key)
        clients[name] = (key, Astra(token))
    if not clients:
        raise ValueError("no_applications")
    return Inference(UsageDb(settings), clients)
