"""
Screenshot helper used to capture the report evidence.

Drives a headless Microsoft Edge instance over the Chrome DevTools Protocol so
pages that need live websockets (Streamlit) and interaction (clicking Predict,
Reload) can be captured as real PNG files.

    python scripts/cdp_shot.py <recipe>

Recipes: frontend (four manual tests), airflow (DAG evidence), page <url> <out>
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websocket

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 9333
SHOTS = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


class Browser:
    def __init__(self, width: int = 1280, height: int = 1600, headless: bool = True):
        args = [
            EDGE,
            f"--remote-debugging-port={PORT}",
            r"--user-data-dir=C:\Users\HP\AppData\Local\Temp\edge-cdp-profile",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            "about:blank",
        ]
        if headless:
            args.insert(1, "--headless=new")
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.ws = None
        self._id = 0
        for _ in range(60):
            time.sleep(0.5)
            try:
                targets = json.loads(
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json").read()
                )
                page = next(t for t in targets if t["type"] == "page")
                self.ws = websocket.create_connection(
                    page["webSocketDebuggerUrl"], timeout=60, max_size=64 * 1024 * 1024
                )
                break
            except Exception:
                continue
        if self.ws is None:
            raise RuntimeError("Could not attach to Edge over CDP")
        self.send("Page.enable")
        self.send("Runtime.enable")

    def send(self, method: str, **params):
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self._id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def goto(self, url: str, wait: float = 3.0):
        self.send("Page.navigate", url=url)
        time.sleep(wait)

    def js(self, expression: str):
        res = self.send(
            "Runtime.evaluate",
            expression=expression,
            returnByValue=True,
            awaitPromise=True,
        )
        return res.get("result", {}).get("value")

    def shot(self, name: str, full_page: bool = True):
        params = {"format": "png"}
        if full_page:
            params["captureBeyondViewport"] = True
        data = self.send("Page.captureScreenshot", **params)["data"]
        SHOTS.mkdir(parents=True, exist_ok=True)
        out = SHOTS / name
        out.write_bytes(base64.b64decode(data))
        print(f"saved {out.name}")
        return out

    def close(self):
        try:
            self.ws.close()
        finally:
            self.proc.terminate()


# --------------------------------------------------------------------------- #
# Streamlit helpers
# --------------------------------------------------------------------------- #
CLICK_BY_TEXT = """
(() => {
  const want = %s;
  const els = [...document.querySelectorAll('button, [role=button]')];
  const el = els.find(e => e.innerText.trim().toLowerCase().includes(want.toLowerCase()));
  if (!el) return 'not found: ' + want;
  el.scrollIntoView({block:'center'});
  el.click();
  return 'clicked: ' + el.innerText.trim();
})()
"""

SET_NUMBER_INPUT = """
(() => {
  const label = %s, value = %s;
  const blocks = [...document.querySelectorAll('div[data-testid="stNumberInput"]')];
  const block = blocks.find(b => b.innerText.trim().startsWith(label));
  if (!block) return 'label not found: ' + label;
  const input = block.querySelector('input');
  const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
  setter.call(input, String(value));
  input.dispatchEvent(new Event('input', {bubbles:true}));
  input.dispatchEvent(new KeyboardEvent('keydown', {key:'Enter', keyCode:13, bubbles:true}));
  input.blur();
  return 'set ' + label + ' = ' + value;
})()
"""


def frontend(base: str = "http://127.0.0.1:8501") -> None:
    b = Browser(width=1280, height=1500)
    try:
        b.goto(base, wait=18)
        print(ascii(b.js("document.body.innerText.slice(0,120)")))
        b.shot("m2b1_frontend_home.png")

        # (a) valid standard property prediction
        print(b.js(CLICK_BY_TEXT % json.dumps("Predict")))
        time.sleep(6)
        b.shot("m2b2_frontend_valid_prediction.png")

        # (b) invalid / out-of-range input -> FastAPI 422
        print(b.js(SET_NUMBER_INPUT % (json.dumps("MedInc"), json.dumps(-3.0))))
        time.sleep(3)
        print(b.js(CLICK_BY_TEXT % json.dumps("Predict")))
        time.sleep(6)
        b.shot("m2b3_frontend_invalid_422.png")

        # restore a valid value
        print(b.js(SET_NUMBER_INPUT % (json.dumps("MedInc"), json.dumps(8.3252))))
        time.sleep(3)

        # (c) stats card: request counter + Airflow batch summary
        print(b.js(CLICK_BY_TEXT % json.dumps("Refresh model & stats")))
        time.sleep(6)
        b.shot("m2b4_frontend_stats_card.png")

        # (d) reload champion model
        print(b.js(CLICK_BY_TEXT % json.dumps("Reload Champion Model")))
        time.sleep(6)
        b.shot("m2b5_frontend_reload.png")
    finally:
        b.close()


def airflow(
    base: str = "http://127.0.0.1:8080",
    user: str = "admin",
    password: str = "admin",
) -> None:
    b = Browser(width=1500, height=1100)
    try:
        b.goto(base, wait=8)
        body = b.js("document.body.innerText.slice(0,200)") or ""
        if "sign in" in body.lower() or "username" in body.lower():
            b.js(
                """
                (() => {
                  const set = (sel, v) => {
                    const el = document.querySelector(sel);
                    if (!el) return false;
                    const s = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype,'value').set;
                    s.call(el, v); el.dispatchEvent(new Event('input', {bubbles:true}));
                    return true;
                  };
                  set('input[name=username]', '%s') || set('#username', '%s');
                  set('input[name=password]', '%s') || set('#password', '%s');
                  const f = document.querySelector('form'); if (f) f.submit();
                  return 'submitted';
                })()
                """
                % (user, user, password, password)
            )
            time.sleep(8)
        b.shot("m1_airflow_home_dags.png")
    finally:
        b.close()


def page(url: str, out: str, wait: float = 6.0, width: int = 1300, height: int = 1000) -> None:
    b = Browser(width=width, height=height)
    try:
        b.goto(url, wait=wait)
        b.shot(out)
    finally:
        b.close()


if __name__ == "__main__":
    recipe = sys.argv[1] if len(sys.argv) > 1 else "frontend"
    if recipe == "frontend":
        frontend(*sys.argv[2:])
    elif recipe == "airflow":
        airflow(*sys.argv[2:])
    elif recipe == "page":
        page(sys.argv[2], sys.argv[3], *[float(a) for a in sys.argv[4:5]])
    else:
        raise SystemExit(f"unknown recipe: {recipe}")
