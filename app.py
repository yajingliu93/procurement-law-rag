"""採購法 RAG：政府採購法、施行細則、子法與工程會金額令問答（Streamlit 版）

流程：問題轉成向量 → 找出最相近的條文 → 依規則補條文 → 連同回答規則交給模型 → 回答並標出條號 → 記一筆 log
檢索、補條文、級距、引用解析與提示詞都在 rag_core.py（Colab 筆記本也用同一份）；這個檔只管網頁、密碼、log 與回饋。
語料版本與條文清單見 data/build_report_v2.md；條文原文在 data/raw/
"""
import csv
import hmac
import importlib
import json
import os
import sys
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import requests
import streamlit as st
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rag_core as core  # noqa: E402

# Streamlit 重跑 app.py 時不會自動重新載入 rag_core（模組留在記憶體裡），
# 推新版後會出現「app 是新的、核心是舊的」。檔案時間變了就重新載入。
_CORE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_core.py")
if getattr(core, "_loaded_mtime", None) != os.path.getmtime(_CORE_FILE):
    core = importlib.reload(core)
    core._loaded_mtime = os.path.getmtime(_CORE_FILE)

# ---------------------------------------------------------------- 固定設定
APP_VERSION = "v2.15-20261222"
PROMPT_VERSION = core.PROMPT_VERSION
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, core.CORPUS_FILE)
GLOSSARY_PATH = os.path.join(BASE_DIR, "data", "glossary.json")
DMAP_PATH = os.path.join(BASE_DIR, "data", "delegation_map.json")
# 已算好的向量（v1 的 236 條）。語料裡有、這個檔沒有的條文，app 啟動時用 OPENAI_API_KEY 補算
INDEX_PATH = os.path.join(BASE_DIR, "data", "index_text-embedding-3-large_B.npz")
EMBED_MODEL = core.EMBED_MODEL          # 必須和建索引時用的模型相同，不能單獨換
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


CONFIG_KEYS = {"OPENAI_API_KEY", "APP_PASSWORD", "LOG_WEBHOOK_URL", "LOG_WEBHOOK_TOKEN", "LLM_MODEL",
               "REASONING_EFFORT", "TOP_K", "MAX_QUESTIONS_PER_SESSION", "FEATURES"}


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
# 功能開關，可在 Secrets 用 FEATURES = "amount,xref,tier" 覆寫（說明見 README 與 rag_core.py）
#   amount：問題提到金額時帶入工程會金額令    xref：順著檢索到的條文的引用關係補條文
#   tier：用程式算金額級距                   decompose：先拆題再檢索（多一次模型呼叫，預設關）
#   kw：問題提到投標家數、流標、採購種類、報價等關鍵字時，直接帶入對應條文；實務用語（減項）附上條文的寫法
#   glossary：回答下方附用語小辭典（只顯示已確認的詞條，預設關）
FEATURES = core.parse_features(secret("FEATURES", core.DEFAULT_FEATURES))

st.set_page_config(page_title="採購法 RAG", page_icon="⚖️")
# 手機上輸入框底下有 Streamlit 平台的徽章（紅色皇冠），app 拿不掉，只能把輸入框往上推，避免誤按
st.markdown("""<style>
/* 左欄範例問題的按鈕文字靠左，跟左欄其他區塊一致（按鈕預設置中）；只套用在左欄 */
[data-testid="stSidebar"] [data-testid="stButton"] button { justify-content: flex-start; text-align: left; }
[data-testid="stSidebar"] [data-testid="stButton"] button > div { justify-content: flex-start; }
[data-testid="stSidebar"] [data-testid="stButton"] button p { text-align: left; }
@media (max-width: 768px) {
  [data-testid="stBottomBlockContainer"], [data-testid="stBottom"] > div { padding-bottom: 84px !important; }
}
</style>""", unsafe_allow_html=True)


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
    entered = st.text_input("請輸入個人存取碼", type="password")
    st.caption("每人一組，用來對應使用紀錄，請勿外借")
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
        st.error("存取碼不對")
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
        "- 這個工具用公開的法規回答問題，但你輸入的問題會送到國外的 AI 服務（OpenAI），也會記進 log；log 會用來改進工具，也可能在去識別化後作為研究分析資料\n"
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


def file_key(path):
    """檔案大小＋修改時間，當成快取函式的參數。
    st.cache_resource 只看函式本身和參數有沒有變，不看函式裡讀的全域變數或檔案內容。
    12/6 起語料從 v2 換到 v5，讀語料的函式沒改，網站就一直沿用 v2（12/7 發現）。檔案一換，這串字跟著變，快取就會重讀"""
    try:
        s = os.stat(path)
        return f"{s.st_size}-{s.st_mtime_ns}"
    except OSError:
        return "missing"


@st.cache_resource(show_spinner="第一次啟動，幫新增的條文建向量（約十幾秒）...")
def load_data(_client, corpus_path, corpus_key, index_key):
    with open(corpus_path, encoding="utf-8") as f:
        corpus = [json.loads(line) for line in f if line.strip()]
    data = np.load(INDEX_PATH)
    cached = {str(i): v for i, v in zip(data["ids"], data["vecs"])}
    missing = [r for r in corpus if r["id"] not in cached]
    if missing:
        new = core.embed_batch(_client, [core.embed_text_of(r) for r in missing], model=EMBED_MODEL)
        for r, v in zip(missing, new):
            cached[r["id"]] = v
    return {
        "corpus": corpus,
        "vecs": np.stack([cached[r["id"]] for r in corpus]),
        "n_reused": len(corpus) - len(missing),
        "n_embedded": len(missing),
    }


client = get_client()
if client is None:
    st.title("⚖️ 採購法 RAG")
    st.error("還沒設定 OPENAI_API_KEY，請到 Streamlit 的 Secrets 設定")
    st.stop()
try:
    DATA = load_data(client, CORPUS_PATH, file_key(CORPUS_PATH), file_key(INDEX_PATH))
except Exception as e:
    st.title("⚖️ 採購法 RAG")
    st.error(f"啟動時建立條文向量失敗，重新整理頁面會再試一次。\n\n{core.friendly_error(e)}")
    st.stop()
RAG = core.LawRAG(DATA["corpus"], DATA["vecs"], client, llm_model=LLM_MODEL, reasoning_effort=REASONING_EFFORT,
                  top_k=TOP_K, features=FEATURES, embed_model=EMBED_MODEL)
BY_ID = RAG.by_id
label_of = RAG.label_of


# ---------------------------------------------------------------- log
LOG_FIELDS = ["log_id", "timestamp", "source", "session_id", "user_label", "question", "answer",
              "retrieved_ids", "retrieved_scores", "top1_score", "cited_ids", "cited_not_in_context",
              "cited_not_in_corpus",
              "top_k", "index_variant", "embed_model", "llm_model", "reasoning_effort",
              "prompt_version", "corpus_version", "corpus_sha", "app_version",
              "sec_retrieval", "sec_llm", "sec_total", "tokens_in", "tokens_out", "error", "ack_time",
              "event", "ref_log_id", "rating", "feedback_comment",
              "features", "added_ids", "added_reasons", "tier_note", "subqueries", "core_version", "merged_ids",
              "query_norm"]
# 回饋另記在試算表的 feedback 分頁（Apps Script 依 event 開頭是不是 feedback 分流），只送回饋用得到的欄位。
# 版本欄記的是「產生那個回答的版本」（從原題帶過來），不是按回饋當下的網站版本。
FEEDBACK_FIELDS = ["log_id", "timestamp", "event", "ref_log_id", "rating", "feedback_comment", "question",
                   "user_label", "session_id", "source", "ack_time",
                   "app_version", "core_version", "prompt_version", "corpus_version", "corpus_sha", "features"]


def write_log(rec):
    """有設定 LOG_WEBHOOK_URL 就送到 Google 試算表；沒有就寫本機檔（平台重開機會消失）"""
    is_feedback = str(rec.get("event", "")).startswith("feedback")
    fields = FEEDBACK_FIELDS if is_feedback else LOG_FIELDS
    row = {k: ("" if rec.get(k) is None else rec.get(k)) for k in fields}
    url = secret("LOG_WEBHOOK_URL")
    if url:
        try:
            r = requests.post(url, json={"token": secret("LOG_WEBHOOK_TOKEN", ""), "record": row}, timeout=8)
            return "sheet" if r.ok and r.text.strip() == "ok" else "failed"
        except Exception:
            return "failed"
    try:
        os.makedirs(LOCAL_LOG_DIR, exist_ok=True)
        prefix = "feedback" if is_feedback else "queries"
        path = os.path.join(LOCAL_LOG_DIR, f"{prefix}_{rec['timestamp'][:10].replace('-', '')}.csv")
        is_new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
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
           "answer": "", "retrieved": [], "extras": [], "index_variant": INDEX_VARIANT, "app_version": APP_VERSION,
           "error": "", "ack_time": st.session_state.get("ack_time", "")}
    rec.update(RAG.settings())
    t0 = datetime.now().timestamp()
    try:
        RAG.answer(question, rec)
    except Exception as e:
        rec["error"] = core.friendly_error(e)
        rec["sec_total"] = round(datetime.now().timestamp() - t0, 2)
    rec["log_status"] = write_log(rec)
    return rec


@st.cache_resource
def load_delegation_map(key):
    try:
        with open(DMAP_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------- 用語小辭典
@st.cache_resource
def load_glossary(key):
    try:
        with open(GLOSSARY_PATH, encoding="utf-8") as f:
            return [t for t in json.load(f)["terms"] if t.get("reviewed")]
    except Exception:
        return []


def glossary_hits(text):
    return [t for t in load_glossary(file_key(GLOSSARY_PATH)) if t["term"] in (text or "")]


# ---------------------------------------------------------------- 回饋（👍／👎，記在 feedback 分頁，用 ref_log_id 對回原本那題）
# event：按 👍／👎 記 feedback；寫補充另記 feedback_comment（rating 照抄，方便閱讀）。
# 統計 👍／👎 只算 event=feedback，補充那列不重複計算。
def feedback_log(rec, rating, comment="", event="feedback"):
    out = {"log_id": uuid.uuid4().hex[:12], "timestamp": datetime.now(TW).isoformat(timespec="seconds"),
           "event": event, "source": "streamlit", "session_id": st.session_state.session_id,
           "user_label": st.session_state.get("user_label", ""), "question": rec["question"],
           "ref_log_id": rec["log_id"], "rating": rating, "feedback_comment": comment,
           "ack_time": st.session_state.get("ack_time", "")}
    for k in ("app_version", "core_version", "prompt_version", "corpus_version", "corpus_sha", "features"):
        out[k] = rec.get(k, "")
    return out


def send_rating(rec, rating):
    if rec.get("feedback") is not None:      # 手機上連點兩下只記一次
        return
    rec["feedback"] = rating
    write_log(feedback_log(rec, rating))


def send_comment(rec):
    text = str(st.session_state.get(f"fbc_{rec['log_id']}", "")).strip()[:MAX_QUESTION_CHARS]
    if text and not rec.get("feedback_comment"):
        rec["feedback_comment"] = text
        write_log(feedback_log(rec, rec.get("feedback"), text, event="feedback_comment"))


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
def show_twins(cid, cited):
    tw = RAG.twins_of(cid)
    if tw:
        names = "、".join(("✓" if t in cited else "") + label_of(t) for t in tw)
        st.caption(f"同文合併：{names} 的文字和這條完全相同，只佔一格")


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
    extras = rec.get("extras", [])
    title = f"📚 參考了 {len(rec['retrieved']) + len(extras)} 條條文（✓ 表示回答有引用，點開看原文）"
    with st.expander(title):
        if rec.get("subqueries"):
            st.caption(f"拆成這幾個小問題分別查：{rec['subqueries']}")
        for h in rec["retrieved"]:
            r = BY_ID[h["id"]]
            mark = "✓" if h["id"] in cited else "　"
            st.markdown(f"**{mark} {r['breadcrumb']}**　`相似度 {h['score']:.3f}`")
            show_twins(h["id"], cited)
            st.text(r["text"])
        if extras:
            st.markdown("**另外帶入的條文**")
        for e in extras:
            r = BY_ID[e["id"]]
            mark = "✓" if e["id"] in cited else "　"
            st.markdown(f"**{mark} {r['breadcrumb']}**　`{e['why']}`")
            show_twins(e["id"], cited)
            st.text(r["text"])
    if rec.get("tier_note"):
        with st.expander("🧮 金額級距（依工程會金額令，程式計算）"):
            st.markdown(rec["tier_note"])
    terms = glossary_hits(rec["answer"]) if "glossary" in RAG.features else []
    if terms:
        with st.expander(f"📖 用語小辭典（{len(terms)} 個詞）"):
            for t in terms:
                refs = "、".join(label_of(c) for c in t["sources"])
                st.markdown(f"**{t['term']}**：{t['plain']}（{refs}）")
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
        f"- 語料：政府採購法、施行細則、{sum(1 for l in RAG.laws if l['level'] == '命令') - 1} 部子法、"
        f"{sum(1 for l in RAG.laws if l['level'] == '行政規則')} 部行政規則、工程會金額令，"
        f"另收{'、'.join(l['name'] + l['partial'].replace('只收', '') for l in RAG.laws if l['partial'])}，共 {len(DATA['corpus'])} 條（點）\n"
        "- **不含**工程會函釋、契約範本、判決與個案\n"
        "- 回答只根據檢索到的條文，僅供參考，不是法律意見"
    )
    with st.expander("收錄的法規"):
        for law in RAG.laws:
            st.markdown(f"- {law['name']}（{law['amended'].replace('民國 ', '').replace(' ', '')}，{law['n']} {law['unit']}{'，' + law['partial'] if law['partial'] else ''}）")
        dmap = load_delegation_map(file_key(DMAP_PATH))
        if dmap:
            st.caption(f"授權子法地圖：政府採購法有 {dmap['n_articles']} 條授權主管機關訂定規定，"
                       f"對到 {dmap['n_sublaws']} 部子法或令，目前收了 {dmap['n_in_corpus']} 部。"
                       "完整對照見 GitHub 的 data/delegation_map.md")
    st.subheader("試試這些問題")
    for ex in EXAMPLES:
        if st.button(ex, width="stretch"):
            st.session_state.pending = ex
    st.divider()
    st.caption(f"本次已問 {len(st.session_state.history)} / {MAX_QUESTIONS} 題")
    st.caption("你的提問與回答會被記錄，用來改進這個工具，也可能在去識別化後作為研究分析資料。只問法規通則，不要輸入個案資訊、個資或機密。")
    st.caption(f"{APP_VERSION}｜核心 {core.CORE_VERSION}｜語料 {RAG.version}（{RAG.sha}）｜{EMBED_MODEL}｜{LLM_MODEL}｜top-{TOP_K}")
    expected = os.path.basename(core.CORPUS_FILE).replace("corpus_", "").replace(".jsonl", "")
    if RAG.version != expected:
        st.warning(f"⚠️ 程式設定的語料是 {expected}，網站實際載入的是 {RAG.version}，請重新啟動網站")
    st.caption(f"向量：{DATA['n_reused']} 條沿用、{DATA['n_embedded']} 條啟動時建立")
    st.caption(f"功能：{', '.join(sorted(RAG.features))}｜提示詞 {PROMPT_VERSION}")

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
