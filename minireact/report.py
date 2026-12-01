"""Export a standalone, offline HTML trace viewer. No keys or API requests."""

import json
from pathlib import Path


def save_result(result, prefix):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    data = result.to_dict()
    prefix.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {"kind": "run", "mode": data["mode"], "question": data["question"],
                "stop_reason": data["stop_reason"]}
    prefix.with_suffix(".jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in [metadata, *data["events"]]) + "\n", encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Mini-ReAct · Trace</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f8fa;color:#17394e;font:16px/1.6 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:50px 24px}h1{font:56px Georgia,serif;margin:8px 0}h2{font-size:24px}
.meta{color:#087f8c;font-weight:650}.muted{color:#67818e}.question{font-size:20px;max-width:850px}
.layout{display:grid;grid-template-columns:1fr 280px;gap:28px;margin-top:30px}article,aside{background:white;padding:24px;border:1px solid #dde8ed;border-radius:12px}
aside{align-self:start;position:sticky;top:20px}button{background:#087f8c;color:white;border:0;border-radius:6px;padding:10px 18px;margin-right:7px;cursor:pointer}
button:disabled{opacity:.4;cursor:default}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.65 ui-monospace,monospace;color:#355266;margin:12px 0 0}
.event{padding:20px 0;border-bottom:1px solid #e5edf1}.tag{font-size:12px;font-weight:750;letter-spacing:.1em;color:#087f8c}
.final{padding:20px;background:#edf8f6;border-radius:8px;margin-top:24px;white-space:pre-wrap}.final a{color:#087f8c}
.metric{font:36px Georgia,serif;margin-top:15px}.error{color:#af6131}@media(max-width:780px){.layout{grid-template-columns:1fr}aside{position:static}h1{font-size:42px}}
</style><main><div class="meta">MODEL → ACTION → OBSERVATION</div><h1>Mini-ReAct</h1>
<p class="question" id="question"></p><p class="muted" id="mode"></p>
<button id="next">下一步</button><button id="all">展开全部</button><button id="reset">重置</button>
<div class="layout"><article><div id="events"></div><div id="answer"></div></article><aside id="stats"></aside></div>
<p class="muted">运行记录只包含动作、工具观察与最终回答，不包含私有推理链。</p></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.querySelector('#data').textContent), events=data.events;
const visible=events.filter(e=>e.kind!=='model');let cursor=0;
const $=s=>document.querySelector(s);$('#question').textContent=data.question;
const modes={scripted_demo:'离线演示 · 固定策略与 Wikipedia 样例；计算器及执行循环为实际运行。',scripted_expert:'离线专家策略 · 用于数据与环境检查，不是训练模型成绩。',local_policy:'本地模型策略 · '+data.stop_reason};
$('#mode').textContent=modes[data.mode]||('真实模型运行 · '+data.stop_reason);
$('#stats').innerHTML='<h2>执行概况</h2>';
for(const [label,value] of [['停止原因',data.stop_reason],['工具调用',data.tool_calls],['工具错误',data.tool_errors],['耗时 / 秒',data.elapsed_seconds]]){
 const block=document.createElement('div');let p=document.createElement('div');p.className='muted';p.textContent=label;block.append(p);
 p=document.createElement('div');p.className='metric';p.textContent=value;block.append(p);$('#stats').append(block);
}
function show(){
 if(cursor>=visible.length)return;const e=visible[cursor++], block=document.createElement('div');block.className='event';
 const label=document.createElement('div');label.className='tag';label.textContent='STEP '+e.step+' · '+e.kind.toUpperCase()+(e.tool?' · '+e.tool:'');block.append(label);
 const code=document.createElement('pre');const {kind,step,tool,...rest}=e;code.textContent=JSON.stringify(rest,null,2);block.append(code);$('#events').append(block);
 if(cursor===visible.length&&data.answer){const answer=document.createElement('div');answer.className='final';answer.textContent=data.answer;$('#answer').append(answer);}
 $('#next').disabled=cursor>=visible.length;
}
$('#next').onclick=show;$('#all').onclick=()=>{while(cursor<visible.length)show()};$('#reset').onclick=()=>{cursor=0;$('#events').replaceChildren();$('#answer').replaceChildren();$('#next').disabled=false};show();
</script></html>""".replace("__DATA__", payload)
    prefix.with_suffix(".html").write_text(page, encoding="utf-8")

