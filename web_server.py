from __future__ import annotations

import csv
import io
import json
import socket
import threading
import secrets
import hmac
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from database import Database
from event_log import log_event, read_recent_events
from planner import Planner


HTML = r'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<title>Touch Planner</title>
<style>
:root{color-scheme:dark;--bg:#202825;--panel:#303b35;--line:#56635b;--green:#607866;--done:#687f70;--todo:#8b715a;--text:#e7ece8}
*{box-sizing:border-box}html,body{margin:0;width:100%;height:100%;background:var(--bg);color:var(--text);font-family:Segoe UI,Arial,sans-serif}
body{display:flex;flex-direction:column;overflow:hidden}.top{display:flex;gap:6px;padding:6px;flex-wrap:nowrap}.top button{flex:1 1 0;min-width:0;height:var(--top-height,68px);font-size:clamp(11px,1.8vw,18px);font-weight:700;overflow-wrap:anywhere}
button{border:1px solid var(--line);border-radius:8px;background:#3a4540;color:var(--text);padding:8px 10px;cursor:pointer;touch-action:manipulation}button:active{background:#536257}button.active{background:var(--green);border:2px solid #a0b7a3}
main{flex:1;min-height:0;min-width:0;display:flex;flex-direction:column;padding:4px}#content{display:flex;flex:1 1 auto;flex-direction:column;width:100%;min-width:0;min-height:0;gap:0}.meta{flex:0 0 22px;height:22px;text-align:right;color:#9ba99f;font-size:12px;padding-right:8px}.bar{flex:0 0 4px;height:4px;background:#3b4740;margin:0 4px 5px}.bar span{display:block;height:100%;background:#8ca58f}.list{overflow-x:hidden;overflow-y:auto;flex:1 1 auto;min-width:0;min-height:0;width:100%;display:flex;flex-direction:column;align-items:stretch;gap:4px;padding:3px;-webkit-overflow-scrolling:touch;overscroll-behavior-y:contain;touch-action:pan-y;scrollbar-gutter:stable}.item{display:block;flex:0 0 auto;width:100%;max-width:100%;min-width:0;min-height:var(--item-height,35px);text-align:left;white-space:normal;overflow-wrap:anywhere;word-break:normal;line-height:1.2;font-size:clamp(16px,2.4vw,25px);padding:8px 11px;touch-action:pan-y}.item.done{background:var(--done)}.item.todo{background:var(--todo);color:#fff5e9}.global{background:#806e5d}.empty{margin:auto;color:#a0ada4;font-size:18px;text-align:center;padding:20px}.footer{flex:0 0 auto;width:100%;max-width:100%;height:58px;margin-top:4px;background:#57483d;border:1px solid #806c59;border-radius:8px;padding:5px 10px;display:flex;align-items:center;gap:10px}.penaltyText{flex:1;overflow:hidden;min-width:0}.penaltyCount{font-weight:bold;color:#ffd7b6;white-space:nowrap}.panel{display:none;overflow:auto;flex:1;padding:12px}.panel.visible{display:block}.field{display:flex;align-items:center;gap:12px;margin:12px 0}.field label{flex:1}.field input{width:min(55%,360px);min-height:48px;font-size:18px;background:#1d2521;color:var(--text);border:1px solid var(--line);border-radius:7px;padding:8px}.action{min-height:52px;font-size:18px;margin:5px}.logs{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;max-height:48vh;overflow:auto;background:#18201c;border:1px solid #45534a;border-radius:8px;padding:10px;font:13px/1.45 monospace;color:#c5cec7}.searchNote{color:#aab7ad;font-size:13px;padding:4px 8px}
@media(max-width:650px){.top{gap:3px;padding:4px}.top button{height:62px;padding:3px;font-size:11px}.item{font-size:18px}.field{align-items:flex-start;flex-direction:column}.field input{width:100%}}
</style></head>
<body>
<div id="loginBox" style="display:none;position:fixed;inset:0;z-index:1000;background:#202825;align-items:center;justify-content:center;padding:20px">
 <form onsubmit="login(event)" style="width:min(420px,100%);background:#303b35;border:1px solid #56635b;border-radius:14px;padding:24px;display:flex;flex-direction:column;gap:14px">
  <h2 style="margin:0">Вход в Touch Planner</h2>
  <label>Логин<input id="loginUser" autocomplete="username" required style="display:block;width:100%;min-height:52px;margin-top:6px;font-size:20px;padding:8px"></label>
  <label>Пароль<input id="loginPass" type="password" autocomplete="current-password" required style="display:block;width:100%;min-height:52px;margin-top:6px;font-size:20px;padding:8px"></label>
  <div id="loginError" style="color:#ffb49d;min-height:20px"></div>
  <button class="action" type="submit">ВОЙТИ</button>
 </form>
</div>
<div id="appRoot" style="display:contents">
<nav class="top">
<button onclick="show('global')" id="btn-global" title="Показать фрагмент общего плана">ОБЩИЕ</button><button onclick="show('day')" id="btn-day" title="Открыть задачи на сегодня">ДЕНЬ</button><button onclick="show('search')" id="btn-search" title="Открыть поиск по дневным задачам в Google">ПОИСК</button><button onclick="show('settings')" id="btn-settings" title="Настройки приложения и журнал событий">НАСТРОЙКИ</button><button onclick="generateDay()" title="Немедленно запустить расчёт дня с учётом дневных лимитов">ЗАПОЛНИТЬ</button><button onclick="refresh(true)" title="Обновить списки и прогресс">ОБНОВИТЬ</button><button onclick="logout()" title="Завершить веб-сеанс">ВЫХОД</button>
</nav>
<main>
<section id="content">
<div id="meta" class="meta">Загрузка…</div><div class="bar"><span id="bar" style="width:0%"></span></div>
<div id="list" class="list"></div>
<div id="footer" class="footer"><div id="penalty" class="penaltyText">—</div><div id="penalty-count" class="penaltyCount">ШТРАФ ×0</div></div>
</section>
<section id="settings" class="panel">
<h3>Настройки интерфейса и поиска</h3>
<div class="field"><label for="searchPrefix">Строка перед текстом поиска</label><input id="searchPrefix" type="text" placeholder="например: tutorial "></div>
<div class="field"><label for="searchEnabled">Включить поиск задач Google</label><input id="searchEnabled" type="checkbox"></div>
<div class="field"><label for="aiTaskCheck">Разрешить AI-проверку покрытия и штрафных задач</label><input id="aiTaskCheck" type="checkbox"></div>
<div class="field"><label for="showPenalty">Показывать штрафные задачи</label><input id="showPenalty" type="checkbox"></div>
<div class="field"><label for="fontSize">Размер текста задач</label><input id="fontSize" type="number" min="10" max="42"></div>
<div class="field"><label for="minTasks">Максимум дневных задач (минимум 4)</label><input id="minTasks" type="number" min="4" max="100"></div>
<div class="field"><label for="sourceLimit">Глобальных тем за цикл (минимум 1)</label><input id="sourceLimit" type="number" min="1" max="100"></div>
<div class="field"><label for="steps">Максимум шагов от одной глобальной темы (AI выбирает число)</label><input id="steps" type="number" min="1" max="12"></div>
<div class="field"><label for="hours">Часов по умолчанию на день</label><input id="hours" type="number" min="0.25" max="16" step="0.25"></div>
<div class="field"><label for="dailyTokens">Максимум токенов ответа AI для дневного планирования</label><input id="dailyTokens" type="number" min="256" max="8192"></div>
<div class="field"><label for="hoursMon">Часов на понедельник</label><input id="hoursMon" type="number" min="0.25" max="16" step="0.25"></div>
<div class="field"><label for="hoursTue">Часов на вторник</label><input id="hoursTue" type="number" min="0.25" max="16" step="0.25"></div>
<div class="field"><label for="hoursWed">Часов на среду</label><input id="hoursWed" type="number" min="0.25" max="16" step="0.25"></div>
<div class="field"><label for="hoursThu">Часов на четверг</label><input id="hoursThu" type="number" min="0.25" max="16" step="0.25"></div>
<div class="field"><label for="hoursFri">Часов на пятницу</label><input id="hoursFri" type="number" min="0.25" max="16" step="0.25"></div>
<div class="field"><label for="hoursSat">Часов на субботу</label><input id="hoursSat" type="number" min="0.25" max="16" step="0.25"></div>
<div class="field"><label for="hoursSun">Часов на воскресенье</label><input id="hoursSun" type="number" min="0.25" max="16" step="0.25"></div>
<div class="field"><label for="topHeight">Высота верхних кнопок, px</label><input id="topHeight" type="number" min="40" max="180"></div>
<div class="field"><label for="globalHeight">Высота строк общих задач, px</label><input id="globalHeight" type="number" min="25" max="180"></div>
<div class="field"><label for="dailyHeight">Высота строк дневных задач, px</label><input id="dailyHeight" type="number" min="25" max="180"></div>
<div class="field"><label for="penaltyHeight">Высота блока штрафа, px</label><input id="penaltyHeight" type="number" min="30" max="180"></div>
<div class="field"><label for="coveredThreshold">Порог покрытия глобальной темы, %</label><input id="coveredThreshold" type="number" min="50" max="100"></div>
<div class="field"><label for="matchThreshold">Порог смыслового совпадения, %</label><input id="matchThreshold" type="number" min="40" max="100"></div>
<div class="field"><label for="port">Порт веб-интерфейса</label><input id="port" type="number" min="1024" max="65535"></div>
<button class="action" onclick="saveSettings()" title="Сохранить параметры веб-интерфейса и планирования">СОХРАНИТЬ НАСТРОЙКИ</button><button class="action" onclick="show('day')" title="Закрыть настройки без сохранения">ОТМЕНА</button>
<p class="searchNote">Изменение порта требует перезапуска приложения. Веб-интерфейс доступен в локальной сети компьютера.</p>
<details id="logsDetails" style="margin-top:18px"><summary style="font-size:18px;padding:12px;cursor:pointer">ЖУРНАЛ СОБЫТИЙ И AI-ЗАПРОСОВ</summary><div id="logContent" class="logs">Нет записей</div><button class="action" onclick="loadLogs()" title="Перечитать последние события и запросы нейросети">ОБНОВИТЬ ЖУРНАЛ</button></details>
</section>
</main>
<script>
let current='day', state=null;
async function api(path,opts={}){let r=await fetch(path,{credentials:'same-origin',headers:{'Content-Type':'application/json'},...opts});let j=await r.json();if(r.status===401){showLogin('Сеанс истёк. Войдите снова.');throw new Error('Требуется вход')}if(!r.ok)throw new Error(j.error||r.statusText);return j}
function show(name){current=name;api('/api/event',{method:'POST',body:JSON.stringify({event:'screen selected',details:{screen:name}})}).catch(()=>{});['global','day','search','settings'].forEach(x=>{let b=document.getElementById('btn-'+x);if(b)b.classList.toggle('active',x===name)});document.getElementById('content').style.display=['global','day','search'].includes(name)?'flex':'none';document.getElementById('settings').classList.toggle('visible',name==='settings');if(name==='settings'){fillSettings();loadLogs()}else render()}
function render(){if(!state)return;document.documentElement.style.setProperty('--top-height',(state.settings.top_button_height||68)+'px');document.documentElement.style.setProperty('--item-height',(current==='global'?(state.settings.global_item_height||35):(state.settings.daily_item_height||35))+'px');document.getElementById('footer').style.height=(state.settings.penalty_item_height||58)+'px';document.getElementById('btn-search').disabled=state.settings.task_search_enabled===false;let tasks=current==='global'?state.global_tasks:state.daily_tasks;let pct=current==='global'?state.global_progress:state.daily_progress;document.getElementById('meta').textContent=Math.round(pct)+'%';document.getElementById('bar').style.width=Math.max(0,Math.min(100,pct))+'%';document.getElementById('list').innerHTML='';document.getElementById('footer').style.display=(current==='day'&&state.settings.show_penalty_tasks!==false)?'flex':'none';let list=document.getElementById('list');if(!tasks.length){list.innerHTML='<div class="empty">'+(current==='global'?'Нет глобальных задач':'Дневной список пуст')+'</div>';return}tasks.forEach(t=>{let b=document.createElement('button');b.className='item '+(current==='global'?'global':(t.completed?'done':'todo'));if(current==='global'){b.style.background=coverageColor(t.coverage_pct||0);if(String(t.id)===String(state.global_focus_id))b.style.border='2px solid #c0b49a'}b.textContent=t.text;b.title=(current==='day'?'Нажмите, чтобы отметить выполнение или снять отметку. ':current==='search'?'Нажмите, чтобы открыть Google по этой задаче. ':'Глобальная учебная тема. ')+t.text;b.dataset.taskId=t.id;if(current==='day')b.onclick=()=>toggle(t.id);else if(current==='search')b.onclick=()=>{let prefix=state.settings.search_prefix||'';window.open('https://www.google.com/search?q='+encodeURIComponent(prefix+t.text),'_blank','noopener');api('/api/search',{method:'POST',body:JSON.stringify({text:t.text,prefix})}).catch(()=>{})};list.appendChild(b)});if(current==='global'&&state.global_focus_id){let f=[...list.children].find(x=>x.dataset.taskId===state.global_focus_id);if(f)requestAnimationFrame(()=>f.scrollIntoView({block:'center'}))}if(current==='day'&&state.penalty){document.getElementById('penalty').textContent=state.penalty.text;document.getElementById('penalty-count').textContent='ШТРАФ ×'+state.penalty.not_completed_count}else{document.getElementById('penalty').textContent='Нет повторяющихся невыполненных задач';document.getElementById('penalty-count').textContent='ШТРАФ ×0'}}
function coverageColor(p){let a=[128,110,93],b=[110,137,118],t=Math.max(0,Math.min(1,p/100));return 'rgb('+a.map((v,i)=>Math.round(v+(b[i]-v)*t)).join(',')+')'}
async function refresh(userInitiated=false){if(userInitiated)api('/api/event',{method:'POST',body:JSON.stringify({event:'manual refresh requested'})}).catch(()=>{});try{state=await api('/api/state');render()}catch(e){document.getElementById('meta').textContent='Ошибка: '+e.message}}
async function toggle(id){try{await api('/api/toggle',{method:'POST',body:JSON.stringify({task_id:id})});await refresh();setTimeout(refresh,1200);setTimeout(refresh,3500)}catch(e){alert(e.message)}}
function fillSettings(){if(!state)return;let s=state.settings;document.getElementById('searchPrefix').value=s.search_prefix||'';document.getElementById('searchEnabled').checked=s.task_search_enabled!==false;document.getElementById('aiTaskCheck').checked=s.ai_task_check_enabled!==false;document.getElementById('showPenalty').checked=s.show_penalty_tasks!==false;document.getElementById('fontSize').value=s.task_font_size||20;document.getElementById('minTasks').value=s.daily_min_tasks||24;document.getElementById('sourceLimit').value=s.daily_source_limit||4;document.getElementById('steps').value=s.daily_steps_per_global||8;document.getElementById('hours').value=s.hours_per_day||2;document.getElementById('dailyTokens').value=s.daily_max_tokens||2048;let wh=Array.isArray(s.weekday_hours)&&s.weekday_hours.length===7?s.weekday_hours:Array(7).fill(s.hours_per_day||2);['hoursMon','hoursTue','hoursWed','hoursThu','hoursFri','hoursSat','hoursSun'].forEach((id,i)=>document.getElementById(id).value=wh[i]);document.getElementById('topHeight').value=s.top_button_height||72;document.getElementById('globalHeight').value=s.global_item_height||35;document.getElementById('dailyHeight').value=s.daily_item_height||35;document.getElementById('penaltyHeight').value=s.penalty_item_height||58;document.getElementById('coveredThreshold').value=s.covered_threshold||90;document.getElementById('matchThreshold').value=s.semantic_match_threshold||75;document.getElementById('port').value=s.web_port||8765}
async function saveSettings(){let v={search_prefix:document.getElementById('searchPrefix').value,task_search_enabled:document.getElementById('searchEnabled').checked,ai_task_check_enabled:document.getElementById('aiTaskCheck').checked,show_penalty_tasks:document.getElementById('showPenalty').checked,task_font_size:+document.getElementById('fontSize').value,daily_min_tasks:+document.getElementById('minTasks').value,daily_source_limit:+document.getElementById('sourceLimit').value,daily_steps_per_global:+document.getElementById('steps').value,hours_per_day:+document.getElementById('hours').value,daily_max_tokens:+document.getElementById('dailyTokens').value,weekday_hours:['hoursMon','hoursTue','hoursWed','hoursThu','hoursFri','hoursSat','hoursSun'].map(id=>+document.getElementById(id).value),top_button_height:+document.getElementById('topHeight').value,global_item_height:+document.getElementById('globalHeight').value,daily_item_height:+document.getElementById('dailyHeight').value,penalty_item_height:+document.getElementById('penaltyHeight').value,covered_threshold:+document.getElementById('coveredThreshold').value,semantic_match_threshold:+document.getElementById('matchThreshold').value,web_port:+document.getElementById('port').value};try{await api('/api/settings',{method:'POST',body:JSON.stringify(v)});await refresh();alert('Настройки сохранены. Для изменения порта перезапустите программу.');show('day')}catch(e){alert(e.message)}}
async function loadLogs(){try{let x=await api('/api/logs');document.getElementById('logContent').textContent=x.events.join('\n')||'Нет записей'}catch(e){document.getElementById('logContent').textContent=e.message}}
async function generateDay(){try{let r=await api('/api/generate-day',{method:'POST',body:'{}'});document.getElementById('meta').textContent=r.started?'Генерация дневного плана…':(r.message||'Уже выполняется');}catch(e){alert(e.message)}}
refresh();setInterval(()=>{if(['global','day','search'].includes(current))refresh();else if(current==='settings'&&document.getElementById('logsDetails')?.open)loadLogs()},5000);show('day');
</script></div><script>
function showLogin(message=''){document.getElementById('appRoot').style.display='none';document.getElementById('loginBox').style.display='flex';document.getElementById('loginError').textContent=message;}
async function login(ev){ev.preventDefault();let r=await fetch('/auth',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:document.getElementById('loginUser').value,password:document.getElementById('loginPass').value})});let j=await r.json();if(!r.ok){document.getElementById('loginError').textContent=j.error||'Ошибка входа';return;}document.getElementById('loginPass').value='';document.getElementById('loginBox').style.display='none';document.getElementById('appRoot').style.display='contents';refresh();}
async function logout(){await fetch('/logout',{method:'POST'});showLogin('Сеанс завершён');}
</script></body></html>'''


def _global_window(tasks: list[dict[str, Any]], threshold: float) -> tuple[list[dict[str, Any]], str | None]:
    if not tasks:
        return [], None
    first_incomplete = next((i for i, t in enumerate(tasks) if float(t.get("coverage_pct", 0)) < threshold), None)
    if first_incomplete is None:
        start = max(0, len(tasks) - 41)
        focus = str(tasks[-1]["id"])
        return tasks[start:], focus
    start = max(0, first_incomplete - 10)
    focus = str(tasks[first_incomplete]["id"])
    return tasks[start:min(len(tasks), first_incomplete + 31)], focus


def build_state(db: Database) -> dict[str, Any]:
    settings = db.get_settings()
    all_global = db.global_tasks()
    threshold = float(settings.get("covered_threshold", 90))
    visible_global, focus = _global_window(all_global, threshold)
    today = date.today().isoformat()
    daily = db.daily_plan(today) or {"tasks": []}
    tasks = daily.get("tasks", [])
    done = sum(bool(x.get("completed")) for x in tasks)
    penalty_rows = db.penalty_tasks(include_ready=False)
    safe_settings = dict(settings)
    # The browser UI does not need the provider secret; never expose it through the LAN API.
    safe_settings.pop("api_key", None)
    safe_settings.pop("web_password", None)
    safe_settings.pop("web_username", None)
    return {
        "global_tasks": visible_global,
        "global_focus_id": focus,
        "global_total": len(all_global),
        "global_progress": db.global_progress(),
        "daily_tasks": tasks,
        "daily_progress": done * 100.0 / len(tasks) if tasks else 0.0,
        "penalty": penalty_rows[0] if penalty_rows else None,
        "settings": safe_settings,
        "date": today,
    }


def parse_csv_text(text: str) -> list[str]:
    if not text.strip():
        return []
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=";,\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(io.StringIO(text), dialect) if any(str(c).strip() for c in r)]
    if not rows:
        return []
    aliases = {"task", "tasks", "topic", "topics", "title", "text", "задача", "задачи", "тема", "темы", "название"}
    headers = [str(x).strip().strip("\ufeff").casefold() for x in rows[0]]
    col = next((i for i, h in enumerate(headers) if h in aliases), 0)
    start = 1 if any(h in aliases for h in headers) else 0
    result, seen = [], set()
    for row in rows[start:]:
        if col >= len(row):
            continue
        value = str(row[col]).strip().strip("\ufeff")
        if value and value.casefold() not in seen:
            seen.add(value.casefold())
            result.append(value)
    return result


class PlannerHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], db: Database, planner: Planner,
                 job_lock: threading.Lock | None = None):
        self.db = db
        self.planner = planner
        self.job_lock = job_lock or threading.Lock()
        self.sessions: set[str] = set()
        super().__init__(address, PlannerRequestHandler)


class PlannerRequestHandler(BaseHTTPRequestHandler):
    server: PlannerHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Avoid noisy request-per-line output; meaningful actions are logged explicitly.
        return

    def _send(self, status: int, payload: Any, content_type: str = "application/json; charset=utf-8") -> None:
        if content_type.startswith("application/json"):
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        else:
            body = str(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length < 0 or length > 2_000_000:
            raise ValueError("Размер запроса превышает 2 МБ")
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Ожидался JSON-объект")
        return data

    def _authorized(self) -> bool:
        cookie = self.headers.get("Cookie", "")
        token = ""
        for part in cookie.split(";"):
            key, sep, value = part.strip().partition("=")
            if sep and key == "tp_session":
                token = value
                break
        return bool(token) and any(hmac.compare_digest(token, valid) for valid in tuple(self.server.sessions))

    def _require_auth(self) -> bool:
        if self._authorized():
            return True
        self._send(401, {"error": "Требуется авторизация"})
        return False

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            log_event("web page opened", remote_ip=self.client_address[0])
            self._send(200, HTML, "text/html; charset=utf-8")
        elif path == "/health":
            self._send(200, {"ok": True})
        elif path.startswith("/api/") and not self._require_auth():
            return
        elif path == "/api/state":
            self._send(200, build_state(self.server.db))
        elif path == "/api/logs":
            self._send(200, {"events": read_recent_events(200)})
        else:
            self._send(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            data = self._body()
            if path == "/auth":
                settings = self.server.db.get_settings()
                username = str(settings.get("web_username", "admin"))
                password = str(settings.get("web_password", "planner123"))
                supplied_user = str(data.get("username", ""))
                supplied_pass = str(data.get("password", ""))
                if not (hmac.compare_digest(supplied_user, username) and hmac.compare_digest(supplied_pass, password)):
                    log_event("web: failed login", remote_ip=self.client_address[0])
                    self._send(401, {"error": "Неверный логин или пароль"})
                    return
                token = secrets.token_urlsafe(32)
                self.server.sessions.add(token)
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Set-Cookie", f"tp_session={token}; HttpOnly; SameSite=Strict; Path=/")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "11")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
                log_event("web: login succeeded", remote_ip=self.client_address[0])
                return
            if path == "/logout":
                cookie = self.headers.get("Cookie", "")
                for part in cookie.split(";"):
                    key, sep, value = part.strip().partition("=")
                    if sep and key == "tp_session":
                        self.server.sessions.discard(value)
                log_event("web: session logged out", remote_ip=self.client_address[0])
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Set-Cookie", "tp_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")
                self.send_header("Content-Length", "11")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
                return
            if path.startswith("/api/") and not self._require_auth():
                return
            if path == "/api/event":
                event = str(data.get("event", "web event"))[:80]
                details = data.get("details", {})
                if not isinstance(details, dict):
                    details = {}
                log_event("web: " + event, **details)
                self._send(200, {"ok": True})
            elif path == "/api/search":
                text = str(data.get("text", ""))[:2000]
                prefix = str(data.get("prefix", ""))[:500]
                log_event("web: task searched", task=text, prefix=prefix, remote_ip=self.client_address[0])
                self._send(200, {"ok": True})
            elif path == "/api/toggle":
                task_id = int(data.get("task_id", 0))
                changed = self.server.db.toggle_daily_task(task_id)
                log_event("web: daily task toggled", task_id=task_id, completed=changed)
                settings = self.server.db.get_settings()
                if bool(settings.get("show_penalty_tasks", True)):
                    def recheck_after_toggle() -> None:
                        with self.server.job_lock:
                            try:
                                result = self.server.planner.refresh_penalties(count_uncompleted=False)
                                log_event("web: penalties rechecked after task toggle", task_id=task_id,
                                          completed=changed, updated=result.get("updated", 0),
                                          ready=result.get("ready", 0), ai_error=result.get("ai_error"))
                            except Exception as exc:
                                log_event("web: penalty recheck failed", task_id=task_id, error=str(exc))
                    threading.Thread(target=recheck_after_toggle, name="web-penalty-recheck", daemon=True).start()
                self._send(200, {"ok": changed})
            elif path == "/api/settings":
                numeric_ranges = {
                    "task_font_size": (10, 42), "daily_min_tasks": (4, 100),
                    "daily_source_limit": (1, 100), "daily_steps_per_global": (1, 12),
                    "hours_per_day": (0.25, 16), "top_button_height": (40, 180),
                    "web_port": (1024, 65535), "global_item_height": (25, 180),
                    "daily_item_height": (25, 180), "penalty_item_height": (30, 180),
                    "covered_threshold": (50, 100), "semantic_match_threshold": (40, 100),
                    "daily_max_tokens": (256, 8192),
                }
                values: dict[str, Any] = {}
                for key, (minimum, maximum) in numeric_ranges.items():
                    if key in data:
                        value = float(data[key])
                        if not minimum <= value <= maximum:
                            raise ValueError(f"Значение {key} должно быть от {minimum} до {maximum}")
                        values[key] = int(value) if key != "hours_per_day" else value
                if "weekday_hours" in data:
                    weekday_hours = data["weekday_hours"]
                    if not isinstance(weekday_hours, list) or len(weekday_hours) != 7:
                        raise ValueError("weekday_hours должен содержать 7 значений от понедельника до воскресенья")
                    parsed_hours = [float(x) for x in weekday_hours]
                    if any(x < 0.25 or x > 16 for x in parsed_hours):
                        raise ValueError("Часы для каждого дня должны быть от 0.25 до 16")
                    values["weekday_hours"] = parsed_hours
                if "search_prefix" in data:
                    prefix = str(data["search_prefix"])
                    if len(prefix) > 500:
                        raise ValueError("Префикс поиска не должен превышать 500 символов")
                    values["search_prefix"] = prefix
                for key in ("task_search_enabled", "ai_task_check_enabled", "show_penalty_tasks"):
                    if key in data:
                        values[key] = bool(data[key])
                self.server.db.set_settings(values)
                safe_values = dict(values)
                for secret_key in ("api_key", "web_password", "web_username"):
                    if secret_key in safe_values:
                        safe_values[secret_key] = "<set>" if safe_values[secret_key] else "<empty>"
                log_event("web: settings saved", settings=safe_values)
                self._send(200, {"ok": True, "saved": sorted(values)})
            elif path == "/api/generate-day":
                if not self.server.job_lock.acquire(blocking=False):
                    self._send(200, {"ok": True, "started": False, "message": "Генерация уже выполняется"})
                    return
                def generate() -> None:
                    try:
                        today = date.today()
                        result = self.server.planner.generate_daily(today, force=True)
                        log_event("web: daily plan generation completed", tasks=len(result.get("tasks", [])))
                    except Exception as exc:
                        log_event("web: daily plan generation failed", error=str(exc))
                    finally:
                        self.server.job_lock.release()
                threading.Thread(target=generate, name="web-daily-generation", daemon=True).start()
                log_event("web: daily plan generation started")
                self._send(200, {"ok": True, "started": True})
            elif path == "/api/refresh":
                self.server.db.refresh_child_coverage()
                log_event("web: coverage refreshed")
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "Not found"})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive HTTP boundary
            log_event("web: request failed", path=path, error=str(exc))
            self._send(500, {"error": str(exc)})


def local_lan_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def create_server(db: Database, planner: Planner, port: int,
                  job_lock: threading.Lock | None = None) -> PlannerHTTPServer:
    return PlannerHTTPServer(("0.0.0.0", int(port)), db, planner, job_lock)
