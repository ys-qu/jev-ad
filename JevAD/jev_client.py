"""
Minimal client for TypeSafe's Jev (System One) API.

The official typesafe-sdk needs Python >= 3.10 while the simulator environment runs Python 3.9,
so we call the HTTP endpoint directly with requests.
Docs: https://docs.typesafe.ai/api
"""
import os
import time

import requests
import yaml

JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
JEV_INPUT_PRICE_PER_MTOK = 0.042  # USD, output tokens are free
RETRY_STATUS = {429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}  # 520-524: transient Cloudflare errors


def load_typesafe_key(config_path: str = "config.yaml", key_path: str = "jev_key.txt") -> str:
    """TYPESAFE_API_KEY from the environment, else jev_key.txt, else config.yaml."""
    key = os.environ.get("TYPESAFE_API_KEY")
    if key:
        return key
    if os.path.exists(key_path):
        with open(key_path) as f:
            key = f.read().strip()
        if "=" in key:  # tolerate `TYPESAFE_API_KEY=...`
            key = key.split("=", 1)[1].strip()
        key = key.strip("'\"")
        if key:
            return key
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = yaml.load(f, Loader=yaml.FullLoader) or {}
        key = cfg.get("TYPESAFE_API_KEY")
        if key:
            return key
    raise RuntimeError(
        "No Jev API key. Get one at https://console.typesafe.ai/keys, then put it in "
        "jev_key.txt, `export TYPESAFE_API_KEY=...`, or add TYPESAFE_API_KEY to config.yaml."
    )


class JevError(RuntimeError):
    pass


class JevClient:
    def __init__(self, api_key: str = None, model: str = "jev-1.13.0",
                 timeout: float = 15.0, max_retries: int = 5) -> None:
        # Pin a versioned model instead of jev-latest so results stay reproducible.
        self.api_key = api_key or load_typesafe_key()
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.total_input_tokens = 0
        self.total_calls = 0

    def system_one(self, state, questions: dict) -> dict:
        """
        Evaluate `state` against typed `questions`.
        Returns {"answers", "usage", "model", "latency_ms", "cost_usd"}.
        """
        body = {"state": state, "model": self.model, "questions": questions}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            start = time.time()
            try:
                res = self.session.post(JEV_ENDPOINT, json=body, headers=headers, timeout=self.timeout)
            except requests.RequestException as e:
                if attempt == self.max_retries:
                    raise JevError(f"Jev connection failed: {e}") from e
                time.sleep(delay)
                delay *= 2
                continue
            latency_ms = (time.time() - start) * 1000
            if res.status_code == 200:
                data = res.json()
                usage = data.get("usage", {})
                self.total_calls += 1
                self.total_input_tokens += usage.get("input_tokens", 0)
                return {
                    "answers": data["answers"],
                    "usage": usage,
                    "model": data.get("model"),
                    "latency_ms": latency_ms,
                    "cost_usd": usage.get("input_tokens", 0) * JEV_INPUT_PRICE_PER_MTOK / 1e6,
                }
            if res.status_code in RETRY_STATUS and attempt < self.max_retries:
                retry_after = res.headers.get("retry-after")
                time.sleep(float(retry_after) if retry_after else delay)
                delay *= 2
                continue
            if res.status_code == 401:
                raise JevError("Jev rejected the API key (401). Check TYPESAFE_API_KEY.")
            raise JevError(f"Jev API returned HTTP {res.status_code}: {res.text[:500]}")
        raise JevError("Jev request failed after retries.")

    @property
    def total_cost_usd(self) -> float:
        return self.total_input_tokens * JEV_INPUT_PRICE_PER_MTOK / 1e6
