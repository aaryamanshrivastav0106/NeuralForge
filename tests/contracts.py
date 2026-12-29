"""Local-only routing, data integrity and malformed input regression tests."""
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import request, error


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.server.calls += 1
        assert not self.headers.get("Authorization")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["model"] in ("primary", "alternate")
        if self.server.delay:
            time.sleep(1.5)
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            self.wfile.write(b'{"choices":[{"message":{"content":"OK"}}]}' if self.server.status==200 else b'{"error":"PRIVATE PROVIDER MESSAGE"}')
        except OSError:
            pass


class Contracts(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home=Path(folder.name)
        self.env={k:v for k,v in os.environ.items() if not k.startswith("NEURALFORGE_")}
        self.env["NEURALFORGE_HOME"]=folder.name
        self.bin=os.environ["NF_BIN"]

    def cli(self,*args,fail=False):
        p=subprocess.run([self.bin,"--json",*args],env=self.env,capture_output=True,timeout=20)
        self.assertEqual(p.returncode!=0,fail,p.stderr[:200])
        return json.loads(p.stderr if fail else p.stdout)

    def test_export_replay_and_credential_exclusion(self):
        f=self.home/"input.txt"
        f.write_text("private message")
        saved=self.cli("analyze","context",str(f),"--save")
        self.assertNotIn("private",json.dumps(saved))
        self.assertEqual(self.cli("export",saved["id"]),saved["record"])
        self.assertTrue(self.cli("replay",saved["id"],str(f))["identical"])
        f.write_text("different")
        self.cli("replay",saved["id"],str(f),fail=True)
        self.cli("reports","../config.json",fail=True)
        self.env["NEURALFORGE_KEY"]=secrets.token_hex(20)
        f.write_text(json.dumps({"expected":self.env["NEURALFORGE_KEY"],"actual":"yes"}))
        self.cli("analyze","classification",str(f),"--save",fail=True)

    def test_batch(self):
        f=self.home/"batch.jsonl"
        case={"prompt":"PRIVATE EXAMPLE","expected":"Mock echo · PRIVATE EXAMPLE"}
        f.write_text(json.dumps(case),encoding="utf8")
        scored=self.cli("gateway","evaluate","mock",str(f),"--save")
        self.assertEqual(scored["record"]["report"]["exact_rate"],1)
        self.assertNotIn(case["prompt"],json.dumps(scored))
        self.cli("gateway","evaluate","auto",str(f),fail=True)
        f.write_text((json.dumps(case)+"\n")*21)
        self.cli("gateway","evaluate","mock",str(f),fail=True)
        f.write_text(json.dumps(case)+"\n{}")
        self.cli("gateway","evaluate","mock",str(f),fail=True)
        self.assertEqual(len(self.cli("gateway","usage")),1)

    def test_policy_inventory_offline(self):
        self.env.update(NEURALFORGE_GROQ_KEY=secrets.token_hex(24),NEURALFORGE_GROQ_MODEL="fixture",
                        NEURALFORGE_OPENROUTER_KEY=secrets.token_hex(24),NEURALFORGE_OPENROUTER_MODEL="fixture/demo:free",
                        NEURALFORGE_CHAIN="groq,openrouter,groq")
        def inventory():
            result=self.cli("gateway","models")
            for name in ("NEURALFORGE_OPENROUTER_KEY","NEURALFORGE_GROQ_KEY"):
                self.assertNotIn(self.env[name],json.dumps(result))
            return {m["id"]:m for m in result["data"]}
        self.assertEqual(set(inventory()),{"mock"})
        self.cli("gateway","policy","free-only")
        self.assertEqual(set(inventory()),{"openrouter","mock","auto"})
        self.cli("gateway","policy","allow-paid-fallback")
        self.assertEqual([x["id"] for x in inventory()["auto"]["routes"]],["groq","openrouter"])
        self.cli("gateway","benchmark","groq",fail=True)
        self.cli("gateway","local","http://bad host",fail=True)

    def fixture(self):
        server=ThreadingHTTPServer(("127.0.0.1",0),Stub)
        server.status=200
        server.calls=0
        server.delay=False
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def test_fallback_timeout_scope_and_malformed_requests(self):
        primary,backup=self.fixture(),self.fixture()
        primary.status=429
        admin,client=secrets.token_hex(24),secrets.token_hex(24)
        self.env.update(NEURALFORGE_KEY=admin,NEURALFORGE_INFERENCE_KEY=client,
                        NEURALFORGE_BACKUP_PORT=str(backup.server_port),NEURALFORGE_BACKUP_MODEL="alternate",
                        NEURALFORGE_CHAIN="local,backup")
        c=self.cli("gateway","local","primary","--port",str(primary.server_port))
        c["timeout"]=1
        (self.home/"config.json").write_text(json.dumps(c))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            url="http://127.0.0.1:"+str(sock.getsockname()[1])
        proc=subprocess.Popen([self.bin,"gui","--quiet","--port",url.split(":")[-1]],env=self.env)
        self.addCleanup(proc.wait,5)
        self.addCleanup(proc.terminate)
        def call(path,body=None,code=200,token=client,mime="application/json"):
            req=request.Request(url+path,headers={"Content-Type":mime,"Authorization":"Bearer "+token},data=body)
            try:
                with request.urlopen(req,timeout=5) as r:
                    self.assertEqual(r.status,code)
                    return json.load(r),r.headers.get("x-neuralforge-route")
            except error.HTTPError as e:
                self.assertEqual(e.code,code)
                self.assertNotIn(b"PRIVATE PROVIDER MESSAGE",e.read())
        for _ in range(100):
            try:
                call("/health")
                break
            except error.URLError:
                time.sleep(.1)
        call("/api/config",code=401)
        call("/api/reports",code=401)
        call("/v1/models")
        path="/v1/chat/completions"
        def chat(model,**kwargs):
            return call(path,json.dumps({"model":model,"messages":[{"role":"user","content":"private"}]}).encode(),**kwargs)
        self.assertEqual(chat("auto")[1],"backup")
        history=call("/api/usage",token=admin)[0]
        self.assertEqual([r["status"] for r in history[-1]["attempts"]],[429,200])
        chat("local",code=429)
        primary.status=401
        chat("auto",code=502)
        primary.status=200
        primary.delay=True
        chat("auto",code=504)
        self.assertEqual(backup.calls,1)
        call(path,b"{}",415,mime="text/plain")
        for invalid in [b"{", b'{"model":"mock","messages":[]}',b'{"model":"mock","stream":42}',b'{"model":"mock","messages":[false]}']:
            call(path,invalid,400)
        stats=call("/api/stats",token=admin)[0]
        self.assertGreaterEqual(stats["total_requests"],1)
        call("/api/stats",code=401,token=client)
        providers=call("/api/providers",token=admin)[0]
        self.assertGreaterEqual(len(providers),9)
        self.assertNotIn(admin,json.dumps(providers))
        call("/api/providers",code=401,token=client)
        req=request.Request(url+"/api/usage",method="DELETE",headers={"Authorization":"Bearer "+client})
        with self.assertRaises(error.HTTPError) as ctx:
            request.urlopen(req,timeout=5)
        self.assertEqual(ctx.exception.code,401)
        req=request.Request(url+"/api/usage",method="DELETE",headers={"Authorization":"Bearer "+admin})
        with request.urlopen(req,timeout=5) as r:
            self.assertEqual(r.status,200)
        self.assertEqual(call("/api/usage",token=admin)[0],[])
        self.assertNotIn("private",(self.home/"usage.json").read_text())

    def test_catalog_37_tools_gguf_and_provider_catalog(self):
        catalog=self.cli("catalog")
        self.assertEqual(len(catalog),37)
        for item in catalog:
            p=subprocess.run(
                [self.bin,"--json","analyze",item["id"],"-"],
                input=item["sample"].encode("utf8"),
                env=self.env,capture_output=True,timeout=20,
            )
            self.assertEqual(p.returncode,0,(item["id"],p.stderr.decode("utf8","replace")))
            out=json.loads(p.stdout)
            self.assertEqual(out.get("kind") or out.get("tool"),item["id"])
        # GGUF v3 synthetic inspection + SafeTensors inspection
        gguf=self.home/"tiny.gguf"
        k=b"general.architecture"
        v=b"llama"
        header=bytearray(b"GGUF")
        header+=struct.pack("<IQQ",3,0,1)
        header+=struct.pack("<Q",len(k))+k+struct.pack("<IQ",8,len(v))+v
        while len(header)%32!=0:
            header.append(0)
        gguf.write_bytes(bytes(header))
        res=self.cli("inspect",str(gguf))
        self.assertEqual(res["format"],"gguf")
        self.assertEqual(res["architecture"],"llama")
        st=self.home/"empty.safetensors"
        st.write_bytes(struct.pack("<Q",2)+b"{}")
        res_st=self.cli("inspect",str(st))
        self.assertEqual(res_st["format"],"safetensors")
        # Corrupt GGUF must not leak path
        bad_gguf=self.home/"secret_path_name.gguf"
        bad_gguf.write_bytes(b"GGUF"+struct.pack("<IQQ",99,0,0))
        err=self.cli("inspect",str(bad_gguf),fail=True)
        self.assertNotIn("secret_path_name",err["error"])
        # Provider templates & stats CLI
        prov=self.cli("gateway","providers")
        ids={p["id"] for p in prov}
        self.assertTrue({"openrouter","groq","openai","gemini","mistral","cerebras","cohere","huggingface","nvidia"}<=ids)
        self.env.update(NEURALFORGE_GEMINI_KEY=secrets.token_hex(24),NEURALFORGE_GEMINI_MODEL="gemini-2.5-flash",NEURALFORGE_GEMINI_FREE="1")
        self.cli("gateway","policy","free-only")
        models={m["id"] for m in self.cli("gateway","models")["data"]}
        self.assertIn("gemini",models)
        self.cli("gateway","chat","mock","hello")
        stats=self.cli("gateway","stats")
        self.assertEqual(stats["total_requests"],1)
        self.cli("gateway","clear-usage")
        self.assertEqual(self.cli("gateway","usage"),[])

    def test_v04_trainer_and_ollama_runtime(self):
        corpus=self.home/"corpus.txt"
        corpus.write_text(("NeuralForge trains local transformers cleanly.\n")*12,encoding="utf8")
        gpt_res=self.cli(
            "train","gpt",str(corpus),
            "--dim","16","--layers","1","--heads","2","--block-size","16",
            "--steps","20","--batch-size","4","--lr","0.02","--save-as","cli-gpt",
        )
        self.assertEqual(gpt_res["kind"],"gpt-training")
        self.assertEqual(gpt_res["saved_model"]["name"],"cli-gpt")
        self.assertIn("cli-gpt",[m["name"] for m in self.cli("model","list")])
        self.assertEqual(self.cli("model","show","cli-gpt")["details"]["family"],"tinygpt")
        run_out=self.cli("run","cli-gpt","Neural","--max-tokens","8","--temperature","0.0")
        self.assertGreater(run_out["completion_tokens"],0)
        self.cli("model","create","cli-alias","--from","cli-gpt","--system","concise","--temperature","0.2")
        self.cli("model","rm","cli-alias")
        self.cli("model","rm","cli-gpt")

        xor_file=self.home/"xor.jsonl"
        xor_rows=[
            {"x":[0,0],"y":0},{"x":[0,1],"y":1},{"x":[1,0],"y":1},{"x":[1,1],"y":0},
        ]*6
        xor_file.write_text("\n".join(json.dumps(r) for r in xor_rows),encoding="utf8")
        mlp_res=self.cli(
            "train","mlp",str(xor_file),
            "--task","classification","--activation","tanh","--hidden","8,8","--steps","80","--lr","0.05",
        )
        self.assertEqual(mlp_res["kind"],"mlp-training")
        self.assertLess(mlp_res["final_loss"],1.0)

        # Live Ollama + OpenAI native server contracts
        admin,client=secrets.token_hex(24),secrets.token_hex(24)
        self.env.update(NEURALFORGE_KEY=admin,NEURALFORGE_INFERENCE_KEY=client)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        url="http://127.0.0.1:"+str(port)
        proc=subprocess.Popen([self.bin,"gui","--quiet","--port",str(port)],env=self.env)
        self.addCleanup(proc.wait,5)
        self.addCleanup(proc.terminate)

        def req_raw(path,method="GET",body=None,token=admin,expected=200):
            headers={"Authorization":"Bearer "+token}
            if body is not None:
                headers["Content-Type"]="application/json"
            r=request.Request(url+path,data=body,method=method,headers=headers)
            try:
                with request.urlopen(r,timeout=15) as resp:
                    self.assertEqual(resp.status,expected)
                    return resp.read()
            except error.HTTPError as e:
                self.assertEqual(e.code,expected,(path,e.code,e.read()))
                return None

        for _ in range(100):
            try:
                req_raw("/health",token=admin)
                break
            except error.URLError:
                time.sleep(0.1)

        train_body=json.dumps({
            "arch":"gpt",
            "text":("alpha beta gamma delta\n")*10,
            "config":{"dim":16,"layers":1,"heads":2,"block_size":16,"steps":15,"batch_size":4,"lr":0.02},
            "save_as":"api-gpt",
        }).encode()
        req_raw("/api/train","POST",train_body,token=client,expected=401)
        trained=json.loads(req_raw("/api/train","POST",train_body,token=admin))
        self.assertEqual(trained["saved_model"]["name"],"api-gpt")

        tags=json.loads(req_raw("/api/tags",token=client))
        self.assertIn("api-gpt",[m["name"] for m in tags["models"]])
        show=json.loads(req_raw("/api/show","POST",b'{"model":"api-gpt"}',token=client))
        self.assertEqual(show["details"]["family"],"tinygpt")

        gen=json.loads(req_raw("/api/generate","POST",b'{"model":"api-gpt","prompt":"alpha","stream":false,"options":{"num_predict":6,"temperature":0}}',token=client))
        self.assertTrue(gen["done"])
        self.assertTrue(gen["response"])

        chat_stream=req_raw("/api/chat","POST",b'{"model":"api-gpt","messages":[{"role":"user","content":"alpha"}],"stream":true,"options":{"num_predict":6,"temperature":0}}',token=client)
        lines=[json.loads(ln) for ln in chat_stream.decode().splitlines() if ln.strip()]
        self.assertTrue(lines[-1]["done"])
        self.assertGreaterEqual(len(lines),2)

        emb=json.loads(req_raw("/api/embed","POST",b'{"model":"api-gpt","input":"alpha"}',token=client))
        self.assertEqual(len(emb["embeddings"][0]),16)

        v1_chat=json.loads(req_raw("/v1/chat/completions","POST",b'{"model":"api-gpt","messages":[{"role":"user","content":"alpha"}],"max_tokens":6,"temperature":0}',token=client))
        self.assertTrue(v1_chat["choices"][0]["message"]["content"])
        v1_sse=req_raw("/v1/chat/completions","POST",b'{"model":"api-gpt","messages":[{"role":"user","content":"alpha"}],"max_tokens":6,"stream":true}',token=client).decode()
        self.assertIn("data: [DONE]",v1_sse)
        v1_emb=json.loads(req_raw("/v1/embeddings","POST",b'{"model":"api-gpt","input":"alpha"}',token=client))
        self.assertEqual(len(v1_emb["data"][0]["embedding"]),16)

        req_raw("/api/create","POST",b'{"model":"api-alias","from":"api-gpt"}',token=client,expected=401)
        req_raw("/api/create","POST",b'{"model":"api-alias","from":"api-gpt"}',token=admin)
        req_raw("/api/delete","DELETE",b'{"model":"api-alias"}',token=client,expected=401)
        req_raw("/api/delete","DELETE",b'{"model":"api-alias"}',token=admin)
        req_raw("/api/delete","DELETE",b'{"model":"api-gpt"}',token=admin)


if __name__=="__main__":
    unittest.main()
