"""採購法 RAG：政府採購法＋施行細則問答（Streamlit 版）

流程：問題轉成向量 → 找出最相近的條文 → 連同回答規則交給模型 → 回答並標出條號 → 記一筆 log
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
APP_VERSION = "v1.1-20261205"
PROMPT_VERSION = "p1"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus_v1.jsonl")
INDEX_PATH = os.path.join(BASE_DIR, "data", "index_text-embedding-3-large_B.npz")
EMBED_MODEL = "text-embedding-3-large"   # 必須和建索引時用的模型相同，不能單獨換
INDEX_VARIANT = "B"                      # B：嵌入時在條文前加章節標頭
LOCAL_LOG_DIR = os.path.join(BASE_DIR, "logs")
TW = ZoneInfo("Asia/Taipei")
MAX_QUESTION_CHARS = 500

EXAMPLES = [
    "哪些情形可以採用限制性招標？",
    "押標金在什麼情況下可以免收？",
    "評選委員會要怎麼組成？",
    "驗收不合格時，機關可以怎麼處理？",
    "廠商得標後不肯簽約，機關可以怎麼處理？",
]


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
            if hmac.compare_digest(str(entered), pw):
                matched = label
        if matched:
            st.session_state.auth_ok = True
            st.session_state.user_label = matched
            st.rerun()
        st.error("密碼不對")
    st.stop()


require_password()


# ---------------------------------------------------------------- 載入語料與索引
@st.cache_resource
def load_data():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = [json.loads(line) for line in f if line.strip()]
    data = np.load(INDEX_PATH)
    ids = [str(x) for x in data["ids"]]
    if ids != [r["id"] for r in corpus]:
        raise ValueError("索引檔和語料對不上，請重建索引")
    import hashlib
    sha = hashlib.sha1("".join(r["text_sha1"] for r in corpus).encode()).hexdigest()[:8]
    return {
        "corpus": corpus,
        "by_id": {r["id"]: r for r in corpus},
        "ids": ids,
        "vecs": data["vecs"],
        "version": corpus[0].get("corpus_version", "unknown"),
        "sha": sha,
    }


@st.cache_resource
def get_client():
    key = secret("OPENAI_API_KEY")
    if not key:
        return None
    return OpenAI(api_key=key, timeout=60, max_retries=1)


DATA = load_data()
BY_ID = DATA["by_id"]
client = get_client()


# ---------------------------------------------------------------- 檢索與回答
def embed(text):
    resp = client.embeddings.create(model=EMBED_MODEL, input=[text])
    v = np.array(resp.data[0].embedding, dtype=np.float32)
    return v / np.linalg.norm(v)


def search(query_vec, k):
    scores = DATA["vecs"] @ query_vec
    order = np.argsort(-scores)[:k]
    return [(DATA["ids"][i], float(scores[i])) for i in order]


SYSTEM_PROMPT = """你是協助查詢《政府採購法》與《政府採購法施行細則》的助理，只能根據使用者提供的條文回答。

規則：
1. 先用一兩句話講結論，再分點說明依據。
2. 每個論點後面標出依據的條文，一律寫成「（政府採購法第22條）」或「（施行細則第33條）」，條號用阿拉伯數字；「第70條之1」寫成「第70-1條」。
3. 提供的條文沒有寫到的事，直接說「提供的條文沒有規定這一點」，不要用一般知識或其他法規補。
4. 目前語料只有政府採購法和施行細則。問題若需要子法、主管機關公告的金額、工程會函釋或個案判斷，說明這部分不在目前語料範圍，不要推測內容。
5. 條文寫「由主管機關定之」這類授權規定時，照實轉述即可，不要猜被授權的內容。
6. 用台灣繁體中文，白話好懂。"""

LAW_CODE = {"政府採購法施行細則": "A0030058", "施行細則": "A0030058", "細則": "A0030058",
            "政府採購法": "A0030057", "本法": "A0030057"}
LAW_NAME = {"A0030057": "政府採購法", "A0030058": "施行細則"}
RE_CITE = re.compile(r"(政府採購法施行細則|施行細則|細則|政府採購法|本法)\s*第\s*(\d+)(?:\s*-\s*(\d+))?\s*條(?:之(\d+))?")


def extract_citations(text):
    cited = []
    for m in RE_CITE.finditer(text or ""):
        sub = m.group(3) or m.group(4)
        cid = f"{LAW_CODE[m.group(1)]}-{m.group(2)}" + (f"-{sub}" if sub else "")
        if cid not in cited:
            cited.append(cid)
    return cited


def label_of(cid):
    return f"{LAW_NAME.get(cid[:8], cid[:8])}第{cid[9:]}條"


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


def friendly_error(e):
    msg = str(e)
    if "credit" in msg.lower() or "quota" in msg.lower():
        return "API 額度用完了，請到 OpenAI 的 Billing 頁面儲值"
    if "api key" in msg.lower() or "401" in msg:
        return "API 金鑰有問題，請檢查 Secrets 裡的 OPENAI_API_KEY"
    return f"{type(e).__name__}: {msg[:300]}"


# ---------------------------------------------------------------- log
LOG_FIELDS = ["log_id", "timestamp", "source", "session_id", "user_label", "question", "answer",
              "retrieved_ids", "retrieved_scores", "top1_score", "cited_ids", "cited_not_in_context",
              "top_k", "index_variant", "embed_model", "llm_model", "reasoning_effort",
              "prompt_version", "corpus_version", "corpus_sha", "app_version",
              "sec_retrieval", "sec_llm", "sec_total", "tokens_in", "tokens_out", "error"]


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
           "source": "streamlit", "session_id": st.session_state.session_id,
           "user_label": st.session_state.get("user_label", ""), "question": question,
           "answer": "", "retrieved": [], "retrieved_ids": "", "retrieved_scores": "", "top1_score": None,
           "cited_ids": "", "cited_not_in_context": "", "top_k": TOP_K, "index_variant": INDEX_VARIANT,
           "embed_model": EMBED_MODEL, "llm_model": LLM_MODEL, "reasoning_effort": REASONING_EFFORT,
           "prompt_version": PROMPT_VERSION, "corpus_version": DATA["version"], "corpus_sha": DATA["sha"],
           "app_version": APP_VERSION, "sec_retrieval": None, "sec_llm": None, "sec_total": None,
           "tokens_in": None, "tokens_out": None, "error": ""}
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
            "cited_not_in_context": " ".join(c for c in cited if c not in ids),
            "sec_llm": round(t2 - t1, 2), "sec_total": round(t2 - t0, 2),
            "tokens_in": getattr(usage, "prompt_tokens", None),
            "tokens_out": getattr(usage, "completion_tokens", None)})
    except Exception as e:
        rec["error"] = friendly_error(e)
        rec["sec_total"] = round(time.time() - t0, 2)
    rec["log_status"] = write_log(rec)
    return rec


# ---------------------------------------------------------------- 顯示
def show_answer(rec):
    if rec["error"]:
        st.error(f"❌ {rec['error']}")
        return
    st.markdown(rec["answer"])
    cited = set(rec["cited_ids"].split())
    if rec["cited_not_in_context"]:
        names = "、".join(label_of(c) for c in rec["cited_not_in_context"].split())
        st.warning(f"回答引用了沒被檢索到的條文：{names}。可能是模型自己的知識，請核對原文。")
    with st.expander(f"📚 檢索到的 {len(rec['retrieved'])} 條條文（✓ 表示回答有引用，點開看原文）"):
        for h in rec["retrieved"]:
            r = BY_ID[h["id"]]
            mark = "✓" if h["id"] in cited else "　"
            st.markdown(f"**{mark} {r['breadcrumb']}**　`相似度 {h['score']:.3f}`")
            st.text(r["text"])
    st.caption(f"⏱️ 檢索 {rec['sec_retrieval']} 秒｜生成 {rec['sec_llm']} 秒｜"
               f"token {rec['tokens_in']} 進 / {rec['tokens_out']} 出")


# ---------------------------------------------------------------- 頁面
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:8]
    st.session_state.history = []

with st.sidebar:
    st.header("關於這個工具")
    st.markdown(
        f"- 語料：政府採購法＋施行細則，共 {len(DATA['corpus'])} 條\n"
        "- **不含**子法、主管機關公告金額、工程會函釋與個案\n"
        "- 回答只根據檢索到的條文，僅供參考，不是法律意見"
    )
    st.subheader("試試這些問題")
    for ex in EXAMPLES:
        if st.button(ex, width="stretch"):
            st.session_state.pending = ex
    st.divider()
    st.caption(f"本次已問 {len(st.session_state.history)} / {MAX_QUESTIONS} 題")
    st.caption("你的提問與回答會被記錄，用來改進這個工具。請不要輸入個資或機密。")
    st.caption(f"{APP_VERSION}｜{EMBED_MODEL}｜{LLM_MODEL}｜top-{TOP_K}")

st.title("⚖️ 採購法 RAG")
st.caption("問政府採購法的問題，回答會標出依據的條文")

if client is None:
    st.error("還沒設定 OPENAI_API_KEY，請到 Streamlit 的 Secrets 設定")
    st.stop()

for rec in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(rec["question"])
    with st.chat_message("assistant"):
        show_answer(rec)

limit_reached = len(st.session_state.history) >= MAX_QUESTIONS
if limit_reached:
    st.info(f"這次已經問了 {MAX_QUESTIONS} 題，重新整理頁面可以再開始")

typed = st.chat_input("輸入問題，例如：哪些情形可以免收押標金？", disabled=limit_reached)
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
