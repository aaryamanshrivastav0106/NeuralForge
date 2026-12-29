"""Run against an isolated loopback fixture. Set NF_BIN and optionally NF_SCREENSHOT."""
import json, os, pathlib, secrets, socket, subprocess, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request as http
from urllib.error import HTTPError
from openai import OpenAI
from playwright.sync_api import sync_playwright

class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value, mime="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(value.encode())

    def do_GET(self):
        assert self.path == "/v1/models"
        self.reply('{"data":[{"id":"fixture"}]}')

    def do_POST(self):
        assert "Authorization" not in self.headers
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["model"] == "fixture"
        if body.get("stream"):
            self.reply('data: {"id":"1","object":"chat.completion.chunk","created":0,"model":"fixture","choices":[{"index":0,"delta":{"content":"stream"}}]}\n\ndata: [DONE]\n\n', "text/event-stream")
        elif self.path == "/v1/chat/completions":
            self.reply('{"id":"1","object":"chat.completion","created":0,"model":"fixture","usage":{"total_tokens":9},"choices":[{"index":0,"message":{"role":"assistant","content":"fixture reply"},"finish_reason":"stop"}]}')
        else:
            assert self.path == "/v1/embeddings"
            self.reply('{"object":"list","data":[{"object":"embedding","index":0,"embedding":[1,2]}]}')

def exercise(url, key, port, home):
    def request(path, code=200, data=None, auth=True, **headers):
        if auth:
            headers["Authorization"] = "Bearer "+key
        if data is not None: headers.setdefault("Content-Type","application/json")
        req = http.Request(url+path, data=data, headers=headers)
        try:
            with http.urlopen(req, timeout=4) as res:
                assert res.status == code
                return json.load(res)
        except HTTPError as e:
            assert e.code == code, (path,e.code,code)
    for _ in range(80):
        try:
            if request("/health",auth=False)["status"] == "ok":
                break
        except OSError:
            time.sleep(.1)
    assert request("/ready",auth=False)["ready"]
    request("/v1/models",401,auth=False)
    request("/api/config",403, Origin="https://example.invalid")
    request("/v1/models",403,Host="example.invalid")
    request("/v1/chat/completions",400,b"{")
    request("/v1/chat/completions",413,b"x"*1048577)
    request("/v1/chat/completions",404,b'{"model":"cloud"}')
    request("/api/reports/invalid",400)
    client = OpenAI(base_url=url+"/v1",api_key=key,max_retries=0,timeout=5)
    assert [m.id for m in client.models.list()] == ["mock"]
    marker="private_test_marker"
    msgs=[{"role":"user","content":marker}]
    chat=client.chat.completions.create
    assert marker in chat(model="mock",messages=msgs).choices[0].message.content
    assert marker in "".join(c.choices[0].delta.content or "" for c in chat(model="mock",messages=msgs,stream=True))
    assert len(client.embeddings.create(model="mock",input="hello").data[0].embedding)==32
    print("Gateway auth, boundary, SDK chat, SSE and embeddings passed")
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        p=browser.new_page(viewport={"width":1366,"height":850})
        errors=[]
        p.on("pageerror", lambda err: errors.append(str(err)))
        p.set_default_timeout(5000)
        p.goto(url)
        p.fill("#key",key)
        p.click("#unlock button")
        p.fill("#prompt","Hello from the local gateway.")
        p.click("#run")
        p.wait_for_selector("#answer:has-text('Mock echo')")
        if os.getenv("NF_SCREENSHOT"):
            p.screenshot(path=os.environ["NF_SCREENSHOT"],full_page=True)
        p.click("#nav-tools")
        p.click("#sample")
        p.check("#persist")
        p.click("#analyze")
        p.wait_for_selector("#report:has-text('duplicate_rows')")
        report=request("/api/reports")[0]
        assert request("/api/reports/"+report)["report"]["duplicate_rows"]==1
        (home/"reports"/report).write_bytes(b"changed")
        request("/api/reports/"+report,400)
        p.uncheck("#persist")
        for kind,selector in [("tokenizer","#chart meter"),("training","#chart canvas"),("classification","#chart table")]:
            p.select_option("#kind",kind)
            p.click("#sample")
            p.click("#analyze")
            p.wait_for_selector(selector)
        if os.getenv("NF_LAB_SCREENSHOT"):
            p.screenshot(path=os.environ["NF_LAB_SCREENSHOT"],full_page=True)
        p.click("#nav-evaluate")
        p.click("#caseSample")
        p.click("#grade")
        p.wait_for_selector("#graded:has-text('true')")
        assert "1" in p.locator("#grades").inner_text()
        p.click("#nav-bench")
        p.check("#keepBench")
        p.fill("#runs","2")
        for n in range(2):
            with p.expect_response("**/api/benchmark") as response:
                p.click("#measure")
            assert response.value.json()["successes"]==2
        p.wait_for_selector("#benchout:has-text('report_id')")
        p.click("#nav-experiments")
        p.wait_for_selector("#base option:has-text('benchmark')",state="attached")
        ids=[item['id'] for item in request("/api/experiments") if item['kind']=='benchmark']
        assert len(ids)==2
        p.select_option("#base",ids[0])
        p.select_option("#candidate",ids[1])
        p.click("#compare")
        p.wait_for_selector("#differences td:has-text('median_ms')")
        p.click("#nav-system")
        p.click("#check")
        p.wait_for_selector("#health:has-text('disabled')")
        p.click("#nav-settings")
        p.check("#enabled")
        p.fill("#port",str(port))
        p.fill("#model","fixture")
        p.select_option("#policy","free-only")
        p.click("#save button:not([type=button])")
        p.wait_for_selector("#saved:has-text('Saved')")
        p.click("#discover")
        p.wait_for_selector("#found:has-text('fixture')")
        assert chat(model="local",messages=msgs).choices[0].message.content=="fixture reply"
        assert next(iter(chat(model="local",messages=msgs,stream=True))).choices[0].delta.content=="stream"
        assert client.embeddings.create(model="local",input="text",encoding_format="float").data[0].embedding==[1,2]
        p.click("#nav-activity")
        p.wait_for_selector("#activity td:has-text('local')")
        assert p.locator("#chart table").inner_text().find("normal")>=0
        p.set_viewport_size({"width":375,"height":800})
        for name in ("activity","play","tools","settings","experiments","system","bench","evaluate"):
            p.click("#nav-"+name)
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), name
        p.click("#lock")
        p.wait_for_selector("#key")
        assert not errors, errors
        browser.close()
    log=(home/"usage.json").read_text()
    assert key not in log and marker not in log
    assert any(row["tokens"]==9 for row in json.loads(log))
    print("GUI, mobile width, report integrity, fixture routing and usage privacy passed")

with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1",0),Fixture) as server:
    threading.Thread(target=server.serve_forever,daemon=True).start()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    key=secrets.token_hex(32)
    env=dict({k:v for k,v in os.environ.items() if not k.startswith("NEURALFORGE_")},NEURALFORGE_HOME=tmp,NEURALFORGE_KEY=key)
    proc=subprocess.Popen([os.environ["NF_BIN"],"gui","--port",str(port),"--quiet"],env=env)
    try:
        exercise("http://127.0.0.1:"+str(port),key,server.server_port,pathlib.Path(tmp))
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        server.shutdown()
