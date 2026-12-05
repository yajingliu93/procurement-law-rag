"""採購法 RAG：政府採購法、施行細則、子法與工程會金額令問答（Streamlit 版）

流程：問題轉成向量 → 找出最相近的條文 → 連同回答規則交給模型 → 回答並標出條號 → 記一筆 log
語料版本與條文清單見 data/build_report_v2.md；條文原文在 data/raw/
"""
import csv
import hmac
import json
import os
import re
import time
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import requests
import streamlit as st
from openai import OpenAI

# ---------------------------------------------------------------- 固定設定
APP_VERSION = "v2.2-20261206"
PROMPT_VERSION = "p2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus_v2.jsonl")
# 已算好的向量（v1 的 236 條）。語料裡有、這個檔沒有的條文，app 啟動時用 OPENAI_API_KEY 補算
INDEX_PATH = os.path.join(BASE_DIR, "data", "index_text-embedding-3-large_B.npz")
EMBED_MODEL = "text-embedding-3-large"   # 必須和建索引時用的模型相同，不能單獨換
INDEX_VARIANT = "B"                      # B：嵌入時在條文前加章節標頭
LOCAL_LOG_DIR = os.path.join(BASE_DIR, "logs")
TW = ZoneInfo("Asia/Taipei")
MAX_QUESTION_CHARS = 500

EXAMPLES = [
    "勞務採購的查核金額和公告金額各是多少？",
    "未達公告金額的採購可以用哪些方式招標？",
    "哪些情形可以採用限制性招標？",
    "押標金在什麼情況下可以免收？",
    "最有利標的評選項目可以包含哪些？",
    "評選委員會要怎麼組成？",
]

PARENT, RULES, NOTICE = "A0030057", "A0030058", "PCC1110100798"


CONFIG_KEYS = {"OPENAI_API_KEY", "APP_PASSWORD", "LOG_WEBHOOK_URL", "LOG_WEBHOOK_TOKEN", "LLM_MODEL",
               "REASONING_EFFORT", "TOP_K", "MAX_QUESTIONS_PER_SESSION"}


def secret(key, default=None):
    """先讀 Streamlit Secrets（也找得到不小心寫進 [passwords] 區塊裡的設定），沒有就讀環境變數"""
    try:
        if key in st.secrets:
            return st.secrets[key]
        for section in st.secrets.values():
            if hasattr(section, "keys") and key in section:
                return section[key]
    except Exception:
        pass
    return os.environ.get(key, default)


LLM_MODEL = secret("LLM_MODEL", "gpt-6-luna")
REASONING_EFFORT = secret("REASONING_EFFORT", "low")
TOP_K = int(secret("TOP_K", 5))
MAX_QUESTIONS = int(secret("MAX_QUESTIONS_PER_SESSION", 30))

st.set_page_config(page_title="採購法 RAG", page_icon="⚖️")


# ---------------------------------------------------------------- 密碼
def password_table():
    """密碼對照表：{標籤: 密碼}。APP_PASSWORD 的標籤是 owner；[passwords] 區塊裡一行一組"""
    table = {}
    try:
        if "passwords" in st.secrets:
            for label, pw in st.secrets["passwords"].items():
                if label not in CONFIG_KEYS and str(pw):
                    table[str(label)] = str(pw)
    except Exception:
        pass
    single = secret("APP_PASSWORD")
    if single and "owner" not in table:
        table["owner"] = str(single)
    return table


def require_password():
    if st.session_state.get("auth_ok"):
        return
    table = password_table()
    if not table:
        st.session_state.user_label = ""
        return
    st.title("⚖️ 採購法 RAG")
    entered = st.text_input("請輸入密碼", type="password")
    if entered:
        matched = None
        for label, pw in table.items():
            # 轉成 bytes 再比：str 版的 compare_digest 遇到中文或全形字會直接報錯
            if hmac.compare_digest(str(entered).encode("utf-8"), pw.encode("utf-8")):
                matched = label
        if matched:
            st.session_state.auth_ok = True
            st.session_state.user_label = matched
            st.rerun()
        st.error("密碼不對")
    st.stop()


require_password()


# ---------------------------------------------------------------- 使用前確認（每次開頁面都要勾一次）
ACK_LABEL = "我了解：只問法規通則，不輸入案名、廠商、底價、預算細節、評選委員等個案資訊"


def require_ack():
    if st.session_state.get("ack_time"):
        return
    st.title("⚖️ 採購法 RAG")
    st.warning(
        "**使用前請先確認**\n\n"
        "- 這個工具用公開的法規回答問題，但你輸入的問題會送到國外的 AI 服務（OpenAI），也會記進 log\n"
        "- 請只問法規通則，**不要輸入**案名、廠商名稱、底價、預算細節、評選委員名單等個案資訊"
        "（政府採購法第34條、行政院生成式AI參考指引第四點）\n"
        "- 例如「我們這案 480 萬想直接找 A 公司」，請改成「400 到 500 萬的勞務案，什麼情況可以限制性招標？」\n"
        "- 回答僅供參考，不是法律意見，請回頭核對條文"
    )
    if st.checkbox(ACK_LABEL):
        st.session_state.ack_time = datetime.now(TW).isoformat(timespec="seconds")
        st.rerun()
    st.stop()


require_ack()


# ---------------------------------------------------------------- 載入語料與索引
@st.cache_resource
def get_client():
    key = secret("OPENAI_API_KEY")
    if not key:
        return None
    return OpenAI(api_key=key, timeout=60, max_retries=1)


def embed_text_of(r):
    """索引 B：條文前加一行章節標頭，和 Colab 建索引的寫法相同"""
    return f"{r['breadcrumb']}\n{r['text']}"


def embed_batch(_client, texts, batch_size=100):
    vecs = []
    for i in range(0, len(texts), batch_size):
        resp = _client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + batch_size])
        vecs.extend(d.embedding for d in resp.data)
    v = np.array(vecs, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@st.cache_resource(show_spinner="第一次啟動，幫新增的條文建向量（約十幾秒）...")
def load_data(_client):
    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = [json.loads(line) for line in f if line.strip()]
    data = np.load(INDEX_PATH)
    cached = {str(i): v for i, v in zip(data["ids"], data["vecs"])}
    missing = [r for r in corpus if r["id"] not in cached]
    if missing:
        for r, v in zip(missing, embed_batch(_client, [embed_text_of(r) for r in missing])):
            cached[r["id"]] = v
    ids = [r["id"] for r in corpus]
    import hashlib
    sha = hashlib.sha1("".join(r["text_sha1"] for r in corpus).encode()).hexdigest()[:8]
    laws = []
    for r in corpus:
        if not laws or laws[-1]["code"] != r["law_code"]:
            laws.append({"code": r["law_code"], "name": r["law_name"], "amended": r["amended_date"], "n": 0})
        laws[-1]["n"] += 1
    return {
        "corpus": corpus,
        "by_id": {r["id"]: r for r in corpus},
        "ids": ids,
        "vecs": np.stack([cached[i] for i in ids]),
        "version": corpus[0].get("corpus_version", "unknown"),
        "sha": sha,
        "laws": laws,
        "n_reused": len(corpus) - len(missing),
        "n_embedded": len(missing),
    }


def friendly_error(e):
    msg = str(e)
    if "credit" in msg.lower() or "quota" in msg.lower():
        return "API 額度用完了，請到 OpenAI 的 Billing 頁面儲值"
    if "api key" in msg.lower() or "401" in msg:
        return "API 金鑰有問題，請檢查 Secrets 裡的 OPENAI_API_KEY"
    return f"{type(e).__name__}: {msg[:300]}"


client = get_client()
if client is None:
    st.title("⚖️ 採購法 RAG")
    st.error("還沒設定 OPENAI_API_KEY，請到 Streamlit 的 Secrets 設定")
    st.stop()
try:
    DATA = load_data(client)
except Exception as e:
    st.title("⚖️ 採購法 RAG")
    st.error(f"啟動時建立條文向量失敗，重新整理頁面會再試一次。\n\n{friendly_error(e)}")
    st.stop()
BY_ID = DATA["by_id"]


# ---------------------------------------------------------------- 檢索與回答
def embed(text):
    resp = client.embeddings.create(model=EMBED_MODEL, input=[text])
    v = np.array(resp.data[0].embedding, dtype=np.float32)
    return v / np.linalg.norm(v)


def search(query_vec, k):
    scores = DATA["vecs"] @ query_vec
    order = np.argsort(-scores)[:k]
    return [(DATA["ids"][i], float(scores[i])) for i in order]


SYSTEM_PROMPT = """你是協助查詢政府採購法規的助理，只能根據使用者提供的參考條文回答。

資料範圍：政府採購法、政府採購法施行細則、八部子法（中央機關未達公告金額採購招標辦法、投標廠商資格與特殊或巨額採購認定標準、機關委託研究發展作業辦法、押標金保證金暨其他擔保作業辦法、最有利標評選辦法、採購評選委員會組織準則、採購評選委員會審議規則、機關主會計及有關單位會同監辦採購辦法），以及工程會金額令（查核金額、公告金額、中央機關小額採購金額，民國112年1月1日生效）。

回答格式：
**結論**：一兩句話直接回答問題。
**白話說明**：用一般人聽得懂的話分點說明怎麼判斷。問題牽涉金額或採購種類時，照「先判斷是工程、財物還是勞務 → 再看金額落在哪個級距 → 最後套用對應規定」的順序說明。
**依據條文**：條列這次用到的條文。

引用規則：
1. 每個論點後面標出依據，寫成「（法規名稱第X條）」。政府採購法和施行細則寫「（政府採購法第22條）」「（施行細則第33條）」，其他子法寫全名，例如「（最有利標評選辦法第5條）」；工程會金額令寫「（工程會金額令）」。
2. 條號用阿拉伯數字；「第70條之1」寫成「第70-1條」。一個括號只放一條，用到多條就分開寫。
3. 參考條文沒有寫到的事，直接說「提供的條文沒有規定這一點」，不要用一般知識補。
4. 工程會函釋、契約範本、法院判決與個案判斷都不在資料範圍；問題需要這些時，說明不在範圍，不要推測。
5. 條文寫「由主管機關定之」這類授權規定時照實轉述；被授權的內容剛好在參考條文裡，就引用那一條。
6. 用台灣繁體中文，少用艱深法律用語；非用不可的術語，第一次出現時用一句話解釋。"""

CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def to_int(s):
    if s.isdigit():
        return int(s)
    total, n = 0, 0
    for ch in s:
        if ch in CN_DIGIT:
            n = CN_DIGIT[ch]
        elif ch in "十百":
            total += (n or 1) * (10 if ch == "十" else 100)
            n = 0
    return total + n


# 法規名稱與常見簡稱 → 代碼；顯示用的短名稱
LAW_CODE = {r["law_name"]: r["law_code"] for r in DATA["corpus"]}
LAW_CODE.update({"施行細則": RULES, "細則": RULES, "本法": PARENT, "採購法": PARENT})
LAW_SHORT = {law["code"]: law["name"] for law in DATA["laws"]}
LAW_SHORT.update({RULES: "施行細則", NOTICE: "工程會金額令"})
NUM = r"(\d+|[一二三四五六七八九十百零〇]+)"
_names = sorted((n for n, c in LAW_CODE.items() if c != NOTICE), key=len, reverse=True)
RE_CITE = re.compile("(" + "|".join(map(re.escape, _names)) + r")\s*第\s*" + NUM + r"(?:\s*-\s*(\d+))?\s*條(?:之" + NUM + ")?")
RE_MORE = re.compile(r"(?:\s*第\s*\S{1,4}?\s*[項款目])*\s*(?:、|，|,|及|與|和|或)\s*第\s*" + NUM + r"(?:\s*-\s*(\d+))?\s*條(?:之" + NUM + ")?")
RE_NOTICE = re.compile(r"工程會金額令|金額令|查核金額、公告金額及中央機關小額採購金額")


def extract_citations(text):
    """抓出回答裡標的條號，轉成語料 id；「最有利標評選辦法第5條、第12條」的第二條也算"""
    text = text or ""
    found = []
    for m in RE_CITE.finditer(text):
        code = LAW_CODE[m.group(1)]
        parts = [(m.group(2), m.group(3) or m.group(4))]
        pos = m.end()
        while True:
            more = RE_MORE.match(text, pos)
            if not more:
                break
            parts.append((more.group(1), more.group(2) or more.group(3)))
            pos = more.end()
        for k, (main, sub) in enumerate(parts):
            found.append((m.start(), k, f"{code}-{to_int(main)}" + (f"-{to_int(sub)}" if sub else "")))
    for m in RE_NOTICE.finditer(text):
        found.append((m.start(), 0, f"{NOTICE}-1"))
    cited = []
    for _, _, cid in sorted(found):
        if cid not in cited:
            cited.append(cid)
    return cited


def label_of(cid):
    code, _, art = cid.partition("-")
    if code == NOTICE:
        return LAW_SHORT[NOTICE]
    return f"{LAW_SHORT.get(code, code)}第{art}條"


def format_context(hits):
    return "\n\n".join(f"[{i}] {BY_ID[cid]['breadcrumb']}（{cid}）\n{BY_ID[cid]['text']}"
                       for i, (cid, _) in enumerate(hits, 1))


def call_llm(messages):
    kwargs = {"model": LLM_MODEL, "messages": messages}
    if REASONING_EFFORT:
        kwargs["reasoning_effort"] = REASONING_EFFORT
    try:
        return client.chat.completions.create(**kwargs)
    except Exception as e:
        if "reasoning" in str(e).lower() and "reasoning_effort" in kwargs:
            kwargs.pop("reasoning_effort")
            return client.chat.completions.create(**kwargs)
        raise


# ---------------------------------------------------------------- log
LOG_FIELDS = ["log_id", "timestamp", "source", "session_id", "user_label", "question", "answer",
              "retrieved_ids", "retrieved_scores", "top1_score", "cited_ids", "cited_not_in_context",
              "cited_not_in_corpus",
              "top_k", "index_variant", "embed_model", "llm_model", "reasoning_effort",
              "prompt_version", "corpus_version", "corpus_sha", "app_version",
              "sec_retrieval", "sec_llm", "sec_total", "tokens_in", "tokens_out", "error", "ack_time",
              "event", "ref_log_id", "rating", "feedback_comment"]


def write_log(rec):
    """有設定 LOG_WEBHOOK_URL 就送到 Google 試算表；沒有就寫本機檔（平台重開機會消失）"""
    row = {k: ("" if rec.get(k) is None else rec.get(k)) for k in LOG_FIELDS}
    url = secret("LOG_WEBHOOK_URL")
    if url:
        try:
            r = requests.post(url, json={"token": secret("LOG_WEBHOOK_TOKEN", ""), "record": row}, timeout=8)
            return "sheet" if r.ok and r.text.strip() == "ok" else "failed"
        except Exception:
            return "failed"
    try:
        os.makedirs(LOCAL_LOG_DIR, exist_ok=True)
        path = os.path.join(LOCAL_LOG_DIR, f"queries_{rec['timestamp'][:10].replace('-', '')}.csv")
        is_new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if is_new:
                w.writeheader()
            w.writerow(row)
        return "local"
    except Exception:
        return "failed"


def ask(question):
    rec = {"log_id": uuid.uuid4().hex[:12], "timestamp": datetime.now(TW).isoformat(timespec="seconds"),
           "event": "ask", "source": "streamlit", "session_id": st.session_state.session_id,
           "user_label": st.session_state.get("user_label", ""), "question": question,
           "answer": "", "retrieved": [], "retrieved_ids": "", "retrieved_scores": "", "top1_score": None,
           "cited_ids": "", "cited_not_in_context": "", "cited_not_in_corpus": "", "top_k": TOP_K, "index_variant": INDEX_VARIANT,
           "embed_model": EMBED_MODEL, "llm_model": LLM_MODEL, "reasoning_effort": REASONING_EFFORT,
           "prompt_version": PROMPT_VERSION, "corpus_version": DATA["version"], "corpus_sha": DATA["sha"],
           "app_version": APP_VERSION, "sec_retrieval": None, "sec_llm": None, "sec_total": None,
           "tokens_in": None, "tokens_out": None, "error": "",
           "ack_time": st.session_state.get("ack_time", "")}
    t0 = time.time()
    try:
        hits = search(embed(question), TOP_K)
        t1 = time.time()
        ids = [cid for cid, _ in hits]
        rec.update({
            "retrieved": [{"rank": i, "id": cid, "score": round(s, 4)} for i, (cid, s) in enumerate(hits, 1)],
            "retrieved_ids": " ".join(ids),
            "retrieved_scores": " ".join(f"{s:.4f}" for _, s in hits),
            "top1_score": round(hits[0][1], 4),
            "sec_retrieval": round(t1 - t0, 2)})
        resp = call_llm([{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": f"參考條文：\n\n{format_context(hits)}\n\n問題：{question}"}])
        t2 = time.time()
        answer = (resp.choices[0].message.content or "").strip()
        cited = extract_citations(answer)
        usage = getattr(resp, "usage", None)
        rec.update({
            "answer": answer,
            "cited_ids": " ".join(cited),
            "cited_not_in_context": " ".join(c for c in cited if c not in ids and c in BY_ID),
            "cited_not_in_corpus": " ".join(c for c in cited if c not in BY_ID),
            "sec_llm": round(t2 - t1, 2), "sec_total": round(t2 - t0, 2),
            "tokens_in": getattr(usage, "prompt_tokens", None),
            "tokens_out": getattr(usage, "completion_tokens", None)})
    except Exception as e:
        rec["error"] = friendly_error(e)
        rec["sec_total"] = round(time.time() - t0, 2)
    rec["log_status"] = write_log(rec)
    return rec


# ---------------------------------------------------------------- 回饋（👍／👎，另記一筆 log，用 ref_log_id 對回原本那題）
def feedback_log(rec, rating, comment=""):
    return {"log_id": uuid.uuid4().hex[:12], "timestamp": datetime.now(TW).isoformat(timespec="seconds"),
            "event": "feedback", "source": "streamlit", "session_id": st.session_state.session_id,
            "user_label": st.session_state.get("user_label", ""), "question": rec["question"],
            "ref_log_id": rec["log_id"], "rating": rating, "feedback_comment": comment,
            "prompt_version": PROMPT_VERSION, "corpus_version": DATA["version"], "app_version": APP_VERSION,
            "ack_time": st.session_state.get("ack_time", "")}


def send_rating(rec, rating):
    rec["feedback"] = rating
    write_log(feedback_log(rec, rating))


def send_comment(rec):
    text = str(st.session_state.get(f"fbc_{rec['log_id']}", "")).strip()[:MAX_QUESTION_CHARS]
    if text:
        rec["feedback_comment"] = text
        write_log(feedback_log(rec, rec.get("feedback"), text))


def show_feedback(rec):
    lid = rec["log_id"]
    if rec.get("feedback") is None:
        c1, c2, _ = st.columns([1, 1, 6])
        c1.button("👍", key=f"up_{lid}", on_click=send_rating, args=(rec, 1), help="這個回答有幫助")
        c2.button("👎", key=f"down_{lid}", on_click=send_rating, args=(rec, -1), help="這個回答有問題")
        return
    st.caption(f"已收到回饋 {'👍' if rec['feedback'] == 1 else '👎'}，謝謝")
    if rec.get("feedback_comment"):
        st.caption("補充說明已送出")
        return
    st.text_input("想補充哪裡好、哪裡不對嗎？（選填，一樣不要輸入個案資訊）", key=f"fbc_{lid}")
    st.button("送出補充", key=f"fbs_{lid}", on_click=send_comment, args=(rec,))


# ---------------------------------------------------------------- 顯示
def show_answer(rec):
    if rec["error"]:
        st.error(f"❌ {rec['error']}")
        return
    st.markdown(rec["answer"])
    cited = set(rec["cited_ids"].split())
    if rec.get("cited_not_in_corpus"):
        names = "、".join(label_of(c) for c in rec["cited_not_in_corpus"].split())
        st.warning(f"回答提到語料裡沒有的條號：{names}。可能是模型記錯或引用其他法規，請核對。")
    if rec["cited_not_in_context"]:
        names = "、".join(label_of(c) for c in rec["cited_not_in_context"].split())
        st.warning(f"回答引用了這次沒檢索到的條文：{names}。可能是模型自己的知識，請核對原文。")
    with st.expander(f"📚 檢索到的 {len(rec['retrieved'])} 條條文（✓ 表示回答有引用，點開看原文）"):
        for h in rec["retrieved"]:
            r = BY_ID[h["id"]]
            mark = "✓" if h["id"] in cited else "　"
            st.markdown(f"**{mark} {r['breadcrumb']}**　`相似度 {h['score']:.3f}`")
            st.text(r["text"])
    st.caption(f"⏱️ 檢索 {rec['sec_retrieval']} 秒｜生成 {rec['sec_llm']} 秒｜"
               f"token {rec['tokens_in']} 進 / {rec['tokens_out']} 出")
    show_feedback(rec)


# ---------------------------------------------------------------- 頁面
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:8]
    st.session_state.history = []

with st.sidebar:
    st.header("關於這個工具")
    st.markdown(
        f"- 語料：政府採購法、施行細則、8 部子法、工程會金額令，共 {len(DATA['corpus'])} 條\n"
        "- **不含**工程會函釋、契約範本、判決與個案\n"
        "- 回答只根據檢索到的條文，僅供參考，不是法律意見"
    )
    with st.expander("收錄的法規"):
        for law in DATA["laws"]:
            st.markdown(f"- {law['name']}（{law['amended'].replace('民國 ', '').replace(' ', '')}，{law['n']} 條）")
    st.subheader("試試這些問題")
    for ex in EXAMPLES:
        if st.button(ex, width="stretch"):
            st.session_state.pending = ex
    st.divider()
    st.caption(f"本次已問 {len(st.session_state.history)} / {MAX_QUESTIONS} 題")
    st.caption("你的提問與回答會被記錄，用來改進這個工具。只問法規通則，不要輸入個案資訊、個資或機密。")
    st.caption(f"{APP_VERSION}｜語料 {DATA['version']}（{DATA['sha']}）｜{EMBED_MODEL}｜{LLM_MODEL}｜top-{TOP_K}")
    st.caption(f"向量：{DATA['n_reused']} 條沿用、{DATA['n_embedded']} 條啟動時建立")

st.title("⚖️ 採購法 RAG")
st.caption("問政府採購法規的問題，回答會標出依據的條文")
st.caption("🔒 只問法規通則，不輸入案名、廠商、底價、預算細節、評選委員等個案資訊")

for rec in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(rec["question"])
    with st.chat_message("assistant"):
        show_answer(rec)

limit_reached = len(st.session_state.history) >= MAX_QUESTIONS
if limit_reached:
    st.info(f"這次已經問了 {MAX_QUESTIONS} 題，重新整理頁面可以再開始")

typed = st.chat_input("只問法規通則，例如：哪些情形可以免收押標金？", disabled=limit_reached)
question = typed or st.session_state.pop("pending", None)

if question and not limit_reached:
    question = question.strip()[:MAX_QUESTION_CHARS]
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("找條文、整理回答中..."):
            rec = ask(question)
        show_answer(rec)
        if rec["log_status"] == "failed":
            st.caption("⚠️ 這筆紀錄沒有寫入成功")
    st.session_state.history.append(rec)
