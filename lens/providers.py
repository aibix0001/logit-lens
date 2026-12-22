"""Remote providers: services with an OpenAI-compatible API that can run an experiment
the host cannot. The store keeps them in one JSON file in the data folder.

The app has no sign-in, so two rules protect a stored key:
- it is never part of an answer to the browser;
- it is dropped when the address of its provider changes, so that nobody can make the
  server send the key to another address.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class Invalid(ValueError):
    """A provider entry that cannot be stored. The message is shown to the user."""


def clean(pid: str, name: str, base_url: str, model: str) -> dict:
    if not ID.match(pid) or len(pid) > 40:
        raise Invalid("The id must be lower-case words joined by hyphens, at most 40 characters.")
    name, base_url, model = name.strip(), base_url.strip().rstrip("/"), model.strip()
    if not name or len(name) > 60:
        raise Invalid("The name must have 1 to 60 characters.")
    parts = urlsplit(base_url)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise Invalid("The address must start with https:// or http:// and name a host.")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise Invalid("The address must not contain a user name, a password, a query or a fragment.")
    if len(base_url) > 300 or len(model) > 200:
        raise Invalid("The address or the model name is too long.")
    return {"id": pid, "name": name, "base_url": base_url, "model": model}


class ProviderStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def _read(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text()).get("providers", [])
        except FileNotFoundError:
            return []

    def _write(self, providers: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # the file holds keys
        with os.fdopen(fd, "w") as fh:
            json.dump({"providers": providers}, fh, indent=1)
        os.replace(temp, self.path)

    @staticmethod
    def _public(p: dict) -> dict:
        return {"id": p["id"], "name": p["name"], "base_url": p["base_url"], "model": p["model"], "key_set": bool(p.get("api_key"))}

    def public(self) -> list[dict]:
        """All providers without their keys."""
        with self._lock:
            return [self._public(p) for p in self._read()]

    def get(self, pid: str) -> dict | None:
        """One provider with its key. For the server's own requests only."""
        with self._lock:
            return next((p for p in self._read() if p["id"] == pid), None)

    def save(self, pid: str, name: str, base_url: str, model: str, api_key: str | None) -> dict:
        """Create or change a provider. `api_key` None keeps the stored key, unless the
        address changed: then the key is dropped. An empty string removes the key."""
        entry = clean(pid, name, base_url, model)
        with self._lock:
            providers = self._read()
            old = next((p for p in providers if p["id"] == pid), None)
            if api_key is None:
                api_key = old.get("api_key", "") if old and old["base_url"] == entry["base_url"] else ""
            entry["api_key"] = api_key.strip()
            providers = [entry if p["id"] == pid else p for p in providers] if old else providers + [entry]
            self._write(providers)
            return self._public(entry)

    def delete(self, pid: str) -> bool:
        with self._lock:
            providers = self._read()
            kept = [p for p in providers if p["id"] != pid]
            if len(kept) != len(providers):
                self._write(kept)
            return len(kept) != len(providers)


def _request(provider: dict, path: str, timeout: float = 20) -> dict:
    headers = {"Accept": "application/json", "User-Agent": "lens"}
    if provider.get("api_key"):
        headers["Authorization"] = f"Bearer {provider['api_key']}"
    request = urllib.request.Request(provider["base_url"] + path, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _post(provider: dict, path: str, body: dict, timeout: float = 90) -> dict:
    headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "lens"}
    if provider.get("api_key"):
        headers["Authorization"] = f"Bearer {provider['api_key']}"
    request = urllib.request.Request(provider["base_url"] + path, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


class ChatError(RuntimeError):
    """A chat request that gave no answer. The message is shown to the user."""


def chat(provider: dict, messages: list[dict], max_tokens: int, post=_post) -> dict:
    """One chat completion in the OpenAI format, without sampling (temperature 0).

    Returns the answer text, the token counts the provider reports (None when it
    reports none), the model name the provider answered with, and the time.
    """
    if not provider.get("model"):
        raise ChatError("This provider has no model name. Add one on the settings page.")
    body = {"model": provider["model"], "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    start = time.perf_counter()
    try:
        data = post(provider, "/chat/completions", body)
        choice = data["choices"][0]
        text = choice["message"]["content"]
        if not isinstance(text, str):
            raise TypeError("content is not text")
    except urllib.error.HTTPError as exc:
        raise ChatError(f"The provider answered {exc.code} {exc.reason}{_error_text(exc)}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ChatError(f"The provider did not answer ({getattr(exc, 'reason', exc)}).") from exc
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ChatError("The answer was not a chat completion in the OpenAI format.") from exc
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return {
        "text": text,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "model": data.get("model") or provider["model"],
        "ms": (time.perf_counter() - start) * 1000,
    }


def _error_text(exc: urllib.error.HTTPError) -> str:
    """The message of an error body in the OpenAI format, if there is one."""
    try:
        message = json.loads(exc.read())["error"]["message"]
    except Exception:
        return ""
    return f": {str(message)[:300]}" if message else ""


def test(provider: dict, request=_request) -> dict:
    """Ask the provider for its models. The answer says in plain words what happened."""
    try:
        data = request(provider, "/models")
        models = [m["id"] for m in data["data"]]
    except urllib.error.HTTPError as exc:
        return {"ok": False, "message": f"The provider answered {exc.code} {exc.reason}."}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "message": f"The provider did not answer ({getattr(exc, 'reason', exc)})."}
    except (ValueError, KeyError, TypeError):
        return {"ok": False, "message": "The answer was not a list of models in the OpenAI format."}
    wanted = provider.get("model", "")
    if wanted and wanted not in models:
        return {"ok": False, "message": f"The provider answered with {len(models)} models, but {wanted} is not one of them."}
    return {"ok": True, "message": f"The provider answered with {len(models)} models." + (f" {wanted} is one of them." if wanted else "")}
