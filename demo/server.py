"""Lightweight stdlib Web demo for the intent-aware GraphRAG system."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from src.generate import answer_query
from src.intent import UNKNOWN, llm_route, route
from src.llm import LLMClient, has_llm_config
from src.retrieval import HybridRetriever

RETRIEVER: HybridRetriever | None = None
CLIENT: LLMClient | None = None


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>GraphRAG Academic Assistant</title>
<style>
:root{--ink:#10223f;--muted:#667085;--line:#dbe3ef;--accent:#1f4e9a;--bg:#f5f7fb;--card:#ffffff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:1050px;margin:0 auto;padding:34px 20px 70px}
.hero{display:flex;justify-content:space-between;gap:20px;align-items:flex-end;margin-bottom:22px}
h1{font-size:30px;line-height:1.2;margin:0 0 8px;letter-spacing:-.4px}
.sub{color:var(--muted);font-size:14px}.tag{font-size:12px;color:var(--accent);background:#eaf1ff;border:1px solid #cfe0ff;padding:4px 9px;border-radius:999px;white-space:nowrap}
.box{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 8px 24px rgba(20,40,80,.05)}
textarea{width:100%;min-height:92px;border:1px solid var(--line);border-radius:10px;padding:12px;font:inherit;resize:vertical;outline:none}
textarea:focus{border-color:#8fb2e8;box-shadow:0 0 0 3px #e8f0ff}
.row{display:flex;gap:10px;align-items:center;margin-top:12px;flex-wrap:wrap}
button{border:0;background:var(--accent);color:#fff;border-radius:9px;padding:10px 18px;font-weight:650;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}.ghost{background:#eef3fb;color:var(--accent)}.muted{color:var(--muted);font-size:13px}
.intent{display:inline-block;font-size:12px;font-weight:700;color:#1e5b3a;background:#e9f8ef;border:1px solid #c6ecd5;border-radius:8px;padding:2px 8px;margin-right:6px}
.answer{margin-top:18px;white-space:pre-wrap}.answer strong{color:var(--accent)}
.cites{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}.cite{font-size:12px;background:#eef3fb;color:#315a95;border-radius:6px;padding:2px 7px}
.evidence{margin-top:22px}.ev{border-top:1px solid var(--line);padding:13px 0}.ev:first-child{border-top:0}
.ev-title{font-weight:650;font-size:14px}.ev-meta{font-size:12px;color:var(--muted);margin:2px 0 5px}
.ev-text{font-size:13px;color:#344054;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.grid{display:grid;grid-template-columns:1.4fr .8fr;gap:18px}@media(max-width:820px){.grid{grid-template-columns:1fr}.hero{display:block}}
.metrics{font-size:13px;color:var(--muted)}.metrics b{color:var(--ink)}
pre{white-space:pre-wrap;word-break:break-word;font-size:12px;background:#0f172a;color:#dbe7ff;border-radius:12px;padding:14px;max-height:310px;overflow:auto}
</style>
</head>
<body><div class="wrap">
<div class="hero"><div><h1>GraphRAG 学术助手</h1>
<div class="sub">意图识别 · BM25 + 知识图谱双路召回 · 带引用回答</div></div>
<span class="tag">AI 3602 Final Project</span></div>
<div class="box">
<textarea id="q" placeholder="例如：What are the key differences between GCN and GAT?"></textarea>
<div class="row"><button id="go">检索并回答</button><button class="ghost" id="searchOnly">只检索</button>
<span class="muted" id="status"></span></div></div>
<div id="out"></div>
<script>
const q=document.getElementById('q'),go=document.getElementById('go'),searchOnly=document.getElementById('searchOnly'),statusEl=document.getElementById('status'),out=document.getElementById('out');
async function run(generate){const query=q.value.trim();if(!query){q.focus();return}go.disabled=searchOnly.disabled=true;statusEl.textContent=generate?'正在检索并生成…':'正在检索…';out.innerHTML='';
try{const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query,generate})});const d=await r.json();if(!r.ok)throw new Error(d.error||'request failed');render(d)}
catch(e){out.innerHTML='<div class="box" style="margin-top:18px;color:#b42318">'+escapeHtml(e.message)+'</div>'}finally{go.disabled=searchOnly.disabled=false;statusEl.textContent=''}}
function render(d){const r=d.route||{};const results=d.results||[];let h='<div class="box" style="margin-top:18px"><span class="intent">'+escapeHtml(r.intent||'n/a')+'</span><span class="muted">conf '+escapeHtml(String(r.confidence??'n/a'))+' · '+escapeHtml(r.source||'rule')+' · '+escapeHtml(r.retrieval_query||'')+'</span>';
if(d.answer){h+='<div class="answer">'+escapeHtml(d.answer)+'</div><div class="cites">'+(d.cited_ids||[]).map(x=>'<span class="cite">'+escapeHtml(x)+'</span>').join('')+'</div>'}
h+='<div class="metrics" style="margin-top:10px">检索 '+results.length+' 篇 · 引用校验 '+escapeHtml(String(d.citation_check))+' · 延迟 '+escapeHtml(String(d.latency||'—'))+'s</div></div>';
h+='<div class="grid" style="margin-top:18px"><div class="box"><div class="ev-title" style="margin-bottom:10px">证据与结果</div><div class="evidence">';
results.forEach(x=>{h+='<div class="ev"><div class="ev-title">['+escapeHtml(x.rank)+'] '+escapeHtml(x.title)+'</div><div class="ev-meta">'+escapeHtml(String(x.year||'n.d.'))+' · '+escapeHtml(x.venue||'')+' · score '+escapeHtml(String(x.score))+'</div><div class="ev-text">'+escapeHtml(x.abstract||'No abstract available.')+'</div></div>'});
h+='</div></div><div class="box"><div class="ev-title" style="margin-bottom:10px">调试信息</div><pre>'+escapeHtml(JSON.stringify(d,null,2))+'</pre></div></div>';out.innerHTML=h}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]))}
go.onclick=()=>run(true);searchOnly.onclick=()=>run(false);q.addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key==='Enter')run(true)});
</script></div></body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "GraphRAGDemo/0.1"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/ask":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            query = str(payload.get("query", "")).strip()
            generate = bool(payload.get("generate", True))
            if not query:
                raise ValueError("query is empty")
            started = __import__("time").perf_counter()
            llm_ready = CLIENT is not None and has_llm_config()
            routed = llm_route(query, CLIENT) if llm_ready else route(query)
            if routed.get("intent") == UNKNOWN:
                response = {
                    "route": routed,
                    "results": [],
                    "answer": "无法判断这是一个 GNN 学术搜索问题。请换一种问法，或补充方法名、论文名或比较对象。",
                    "claims": [],
                    "citation_check": None,
                    "cited_ids": [],
                    "evidence": [],
                    "usage": {},
                }
            elif generate and llm_ready:
                result = answer_query(
                    query, RETRIEVER, CLIENT, top_k=8, evidence_limit=8, routed=routed
                )
                response = {
                    "route": result["route"],
                    "results": result["retrieval"]["results"],
                    "answer": result.get("answer", ""),
                    "claims": result.get("claims", []),
                    "citation_check": result.get("citation_validation", {}).get("citation_check"),
                    "cited_ids": result.get("citation_validation", {}).get("cited_ids", []),
                    "evidence": result.get("evidence", []),
                    "usage": result.get("usage", {}),
                }
            else:
                retrieval = RETRIEVER.search(
                    query,
                    top_k=8,
                    intent=routed["intent"],
                    min_year=routed["min_year"],
                    retrieval_query=routed.get("retrieval_query") or None,
                    comparison_entities=routed.get("comparison_terms") or None,
                )
                response = {
                    "route": routed,
                    "results": retrieval["results"],
                    "answer": "",
                    "citation_check": None,
                    "cited_ids": [],
                    "evidence": [],
                }
            response["latency"] = round(__import__("time").perf_counter() - started, 2)
            self._send(
                200,
                json.dumps(response, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )
        except Exception as exc:  # surface a useful error to the demo client
            self._send(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[demo] {self.address_string()} {fmt % args}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    global RETRIEVER, CLIENT
    print("loading corpus + graph index...")
    RETRIEVER = HybridRetriever()
    CLIENT = LLMClient() if has_llm_config() else None
    print(f"serving http://{args.host}:{args.port}  llm={bool(CLIENT)}")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
