"""採購法 RAG 的核心：檢索、補條文、算金額級距、解析引用、提示詞

網站（app.py）和 Colab 筆記本都讀這一份，改一次兩邊同時生效。
這個檔不依賴 Streamlit，只需要 numpy 和一個 OpenAI client。

    rag = LawRAG(corpus, vecs, client)          # corpus：corpus_v2.jsonl 讀進來的 list；vecs：和 corpus 同順序的向量
    out = rag.answer("勞務採購的查核金額是多少？")
    out["answer"], out["cited_ids"], out["added_ids"] ...
"""
import copy
import hashlib
import re
import time

import numpy as np

CORE_VERSION = "c11-20261222"
PROMPT_VERSION = "p9"
EMBED_MODEL = "text-embedding-3-large"   # 必須和建索引時用的模型相同
CORPUS_FILE = "data/corpus_v8.jsonl"     # 網站和 Colab 都從這裡知道目前用哪一版語料
DEFAULT_FEATURES = "amount,xref,tier,dedup,kw"
ALL_FEATURES = ("amount", "xref", "tier", "dedup", "kw", "decompose", "glossary")
EXTRA_MAX = 6        # 檢索以外另外帶入的條文上限
XREF_MAX = 3         # 其中順著引用關係帶入的上限

PARENT, RULES, NOTICE = "A0030057", "A0030058", "PCC1110100798"

# 關鍵字補條文（kw）：問題用到這些詞，就直接帶入對應條文，不靠檢索運氣
# 來源是 12/8 部門試用的真實問題：
#   「公開招標一定要三家廠商參與第一投標嗎？」沒找到第 48 條，回答成「沒有規定要三家」（答錯）
#   「雲端服務是勞務採購還是財務採購」沒帶到第 7 條，答不出資訊服務屬於勞務
#   「那些採購性質..可以公開徵求或提供報價單就可以」沒帶到金額令，回答說沒有公告金額的數值
KEYWORD_RULES = [
    # 「幾家」「家數」「兩家」這類問法也算；「同一家」「每家」「第一家」不算
    (re.compile(r"三家|幾家|家數|流標|(?<![同每第])[一二兩三四五1-9１-９]\s*家(?!具)"),
     ["A0030057-48", "A0030058-55"], "提到投標家數或流標"),
    (re.compile(r"採購種類|哪一?[種類]採購|屬於哪一?[種類]|(勞務|財物|財務|工程)(採購)?\s*(還是|或是)"),
     ["A0030057-7"], "問採購種類"),
    # 報價、未達公告金額都要知道公告金額是多少，一律帶金額令（amount 功能只認「金額」這類詞）
    (re.compile(r"報價|未達公告金額"), [f"{NOTICE}-1"], "提到報價或未達公告金額"),
    # 問「拿報價單就能採購」的，再帶公開取得報價的規定：採購法第 49 條、未達公告金額招標辦法第 2 條
    (re.compile(r"報價單|書面報價|企劃書|公開徵求|公開取得|未達公告金額"),
     ["A0030057-49", "A0030067-2"], "提到公開取得報價或未達公告金額"),
    # 12/16 兩題都沒找到：問「限制性招標注意事項、金額」沒帶到未達公告金額怎麼辦（招標辦法第 2 條）；
    # 追問「不經公告程序，廠商怎麼知道招標資訊」沒找到限制性招標的定義（第 18 條）和徵求受邀廠商的公告（細則第 23-1 條）
    (re.compile(r"限制性招標|限制性|限制招標|限招|不經公告"),
     ["A0030057-18", "A0030058-23-1", "A0030067-2"], "提到限制性招標或不經公告程序"),
    # v8 收了資通安全管理法第 10 條：條文寫「受託者」「資通系統」，使用者說「廠商」「資安」
    (re.compile(r"(委外|委託|外包|受託).*(資安|資通安全)|(資安|資通安全).*(委外|委託|外包|受託)|資安(要求|條款|責任)"),
     ["A0030297-10"], "提到委外的資安要求"),
]

# 用語對照（也屬於 kw）：同事用實務說法問，條文用的是另一個詞，檢索和回答都會對不上
#   「減項交貨」同一位同事換了三種問法，系統每次都回「條文沒有減項交貨這個用語」
#   每組：（觸發的詞, 帶入的條文, 帶入原因, 給模型的對照說明）
TERM_RULES = [
    # 12/21 真實問題：「限制性招標 vs 評分最低標」回答找不到；「評分及格那是什麼」講成最有利標的合格分數。細則第 64-2 條在語料裡，兩題都沒找到
    (re.compile(r"評分.{0,6}(最低標|及格)|及格.{0,4}(最低標|分數|廠商)|最低標.{0,6}評分"),
     ["A0030058-64-2", "A0030057-52"], "「評分及格最低標」的條文：施行細則第 64-2 條",
     "使用者說的「評分最低標」「評分及格」，實務上多半指「評分及格最低標」，條文裡沒有這個名稱，規定在施行細則第 64-2 條："
     "先採評分方式審查，總平均評分在及格分數以上的廠商才開價格標，再採最低標決標；評分項目不包括價格。它是最低標決標的一種做法"
     "（依政府採購法第 52 條第 1 項第 1 款或第 2 款）。最有利標評選也會訂分數門檻，條文寫「合格分數」，那是另一套制度，得標的不是最低價；"
     "使用者沒有說明是哪一種時，兩種都要講，並說明差別。它是決標方式，和公開招標、限制性招標這類招標方式是兩個不同的層次，不要當成同一類互相比較。"),
    (re.compile(r"減項|減帳|減賬|減少(交貨|供應|履約)?(項目|數量)"),
     ["PCC0880525-32", "PCC0880525-24", "PCC0880525-20"], "「減項」的條文用語：契約變更、減賬",
     "使用者說的「減項」「減項交貨」「減帳」是實務用語；條文裡對應的寫法是「契約變更」「增減履約項目或數量」"
     "「加減賬結算」（條文寫「減賬」，一般也寫作「減帳」）。"),
    # 題庫 #35「可以限制陸資廠商或大陸地區產品參與投標嗎？」：v7 收了這兩部，向量檢索前 5 名仍沒有它們
    (re.compile(r"陸資|中資|陸企|陸製|大陸(地區)?(廠商|產品|製|地區)|中國(大陸)?(廠商|產品|製)|國家安全|國安"),
     ["A0030057-17", "A0030072-7-1", "A0030314-2"], "「陸資」的條文用語：大陸地區廠商；涉及國家安全的採購",
     "使用者說的「陸資」「中資」「中國廠商」是實務用語；條文寫「大陸地區廠商」（外國廠商參與非條約協定採購處理辦法第 7-1 條："
     "準用外國廠商之規定）。涉及國家安全的採購，依政府採購法第 17 條第 4 項授權的辦法，可以在招標文件限制廠商資格。"),
    # 12/22 真實問題，換了三種問法都沒找到：「減價驗收的3%要怎麼算，(驗收款項目中有一個3%的東西)」
    # 「驗收時是否有類似手續費之類的 3% 費用」「驗收過程中，是否有任何費用為 3%」。條文叫「保固保證金」，使用者不知道這個名稱
    # 「百分之三」後面接「十」是 30%，不算；要同時提到驗收、付款這類情境才算
    (re.compile(r"(?s)^(?=.*(百分之三(?![十點])|[3３三]\s*趴))(?=.*(驗收|減價|尾款|付款|請款|結算|扣|保固|保證金|費用|手續費))"
                r"|保固[金款]"),
     ["A0030079-25", "A0030079-24", "A0030079-28"], "「驗收時的 3%」的條文用語：保固保證金",
     "使用者說的驗收或付款時的「3%」「保固金」，條文裡和驗收付款有關、又寫到百分之三的是「保固保證金」：廠商在驗收付款前繳納，"
     "可以用應付契約價金代替，也就是從驗收款扣留（押標金保證金暨其他擔保作業辦法第 24 條）；額度以不逾契約金額的百分之三為原則（第 25 條）；"
     "保固期滿、沒有待解決事項就發還（第 28 條）。它是保證金，不是手續費，也不是減價金額；減價金額怎麼算是另一件事（施行細則第 98 條）。"
     "條文寫以「契約金額」計算，沒有寫減價收受後要不要改用減價後的金額；問到時照實說明，請使用者看招標文件和契約怎麼寫。"
     "使用者的 3% 也可能是契約另外約定的項目，要提醒對照契約的項目名稱。"),
    # 題庫 #52「資訊服務案可以禁止廠商使用中國廠牌的設備或軟體嗎？」：採購法規只管廠商資格，產品限制在資通安全管理法第 11 條
    (re.compile(r"(中國|大陸|(?<!登)陸)(地區)?的?(製|牌|廠牌|品牌|設備|軟體|產品|系統)|危害國家資通安全"),
     ["A0030297-11", "A0030057-17"], "「中國廠牌」「陸製產品」的條文用語：危害國家資通安全產品",
     "使用者說的「中國廠牌」「陸製產品」，資通安全管理法的寫法是「危害國家資通安全產品」（第 11 條）：公務機關原則上不得下載、安裝或使用，"
     "因業務需求且沒有替代方案時，經核可並報主管機關核定才能專案使用。條文沒有寫中國或大陸廠牌一律算在內；"
     "哪些產品算、名單在哪裡，不在資料範圍，要說明清楚，不要直接說全部禁用或全部可用。廠商資格的限制是另一件事，看政府採購法第 17 條。"),
]

SYSTEM_PROMPT = """你是協助查詢政府採購法規的助理，只能根據系統找到的參考條文回答。參考條文是系統檢索帶入的，使用者看不到，也不是使用者提供的；提到時寫「這次找到的條文」，不要寫「你提供的條文」。

資料範圍：{scope}

回答格式：
**結論**：一兩句話直接回答問題。
**白話說明**：用一般人聽得懂的話分點說明怎麼判斷。問題牽涉金額或採購種類時，照「先判斷是工程、財物還是勞務 → 再看金額落在哪個級距 → 最後套用對應規定」的順序說明。
**依據條文**：條列這次用到的條文。

引用規則：
1. 每個論點後面標出依據，寫成「（法規名稱第X條）」。政府採購法和施行細則寫「（政府採購法第22條）」「（施行細則第33條）」，其他子法寫全名，例如「（最有利標評選辦法第5條）」；工程會金額令寫「（工程會金額令）」。
2. 條號用阿拉伯數字；「第70條之1」寫成「第70-1條」。一個括號只放一條，用到多條就分開寫。
3. 參考條文沒有寫到的事，寫「這次找到的條文沒有提到這一點」，不要寫成「沒有規定」或「法規沒有規定」，因為可能只是沒找到；也不要用一般知識補。結論不能建立在「找不到」上：例如找到的條文沒提到投標家數，不能就回答「不需要三家」，要說這次找到的條文沒提到，建議查原文或換個問法再問。
4. 工程會函釋、契約範本、法院判決與個案判斷都不在資料範圍；問題需要這些時，說明不在範圍，不要推測。
5. 條文寫「由主管機關定之」這類授權規定時照實轉述；被授權的內容剛好在參考條文裡，就引用那一條。
6. 用台灣繁體中文，少用艱深法律用語；非用不可的術語，第一次出現時用一句話解釋。
7. 參考條文裡標【補充】的，是系統依金額或條文引用關係另外帶入的，和檢索到的條文一樣可以引用。
8. 有【程式計算的金額級距】時，級距直接採用，不要自己重算；那是系統依工程會金額令算出來的，提到時寫「依工程會金額令」，不要說成使用者提供的。說明時仍要引用工程會金額令和相關條文。採購種類如果是程式從字面猜的，請依政府採購法第7條確認，判斷不了就說需要確認。
9. 條文標【與某某第X條文字相同】時，代表另一部法規有一字不差的條文。引用時選和問題情境相符的那部（例如問資訊服務就引資訊服務廠商評選及計費辦法）；情境不明時兩部都列。
10. 有【用語對照】時，代表使用者用的是實務說法，條文用的是另一個詞。回答時先用一句話說明「實務上說的○○，條文裡的寫法是△△」，再依條文回答；不要以「條文沒有○○這個用語」當結論。
11. 條文有「除……外」「但……不在此限」「另有規定者，從其規定」這類例外或但書時，結論要把例外一起寫出來，不能只寫原則。例如條文寫「除其他法令另有規定者外，不應予以限制」，結論不能只寫「不能限制」，要寫「原則上不能限制，但其他法令另有規定的除外」。同一條有好幾項時，每一項都要看過，和問題有關的項都要提到。"""

DECOMPOSE_PROMPT = """把使用者關於政府採購法規的問題，拆成最多 3 個可以分別去查條文的小問題。
例如「委託研究案 500 萬要怎麼招標、要不要監辦」可拆成：委託研究屬於哪一種採購／公告金額以上的勞務採購要用什麼招標方式／公告金額以上的採購誰要監辦。
每行一個小問題，不要編號、不要解釋。問題本身已經很單純，就只回原問題一行。"""


# ---------------------------------------------------------------- 共用小工具
def parse_features(value):
    if isinstance(value, (set, list, tuple)):
        return {str(f).strip() for f in value if str(f).strip()}
    return {f.strip() for f in str(value or "").split(",") if f.strip()}


def embed_text_of(r):
    """索引 B：條文前加一行章節標頭"""
    return f"{r['breadcrumb']}\n{r['text']}"


def corpus_sha(corpus):
    """語料指紋：所有條文 text_sha1 串起來再取 SHA-1 前 8 碼；網站和 Colab 的 log 都記這個"""
    return hashlib.sha1("".join(r["text_sha1"] for r in corpus).encode()).hexdigest()[:8]


def law_list(corpus):
    laws = []
    for r in corpus:
        if not laws or laws[-1]["code"] != r["law_code"]:
            laws.append({"code": r["law_code"], "name": r["law_name"], "amended": r["amended_date"], "n": 0,
                         "unit": "點" if r["article_label"].endswith("點") else "條",
                         "level": r.get("law_level", "命令"), "partial": r.get("law_partial", "")})
        laws[-1]["n"] += 1
    return laws


def normalize(v):
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        return v / np.linalg.norm(v)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed_batch(client, texts, model=EMBED_MODEL, batch_size=100):
    vecs = []
    for i in range(0, len(texts), batch_size):
        resp = client.embeddings.create(model=model, input=texts[i:i + batch_size])
        vecs.extend(d.embedding for d in resp.data)
    return normalize(np.array(vecs, dtype=np.float32))


def call_llm(client, model, messages, reasoning_effort=None):
    kwargs = {"model": model, "messages": messages}
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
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
        return "API 金鑰有問題，請檢查 OPENAI_API_KEY"
    return f"{type(e).__name__}: {msg[:300]}"


# ---------------------------------------------------------------- 條號（中文數字 → 阿拉伯數字）
CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def cn_number(s):
    if s.isdigit():
        return int(s)
    total, n = 0, 0
    for ch in s:
        if ch in CN_DIGIT:
            n = CN_DIGIT[ch]
        elif ch in "十百千":
            total += (n or 1) * {"十": 10, "百": 100, "千": 1000}[ch]
            n = 0
    return total + n


# ---------------------------------------------------------------- 查詢正規化（只用在找條文，回答時模型看到的仍是原題）
# 語料裡的百分比一律寫成「百分之五」，沒有任何「%」符號；問題寫「5%」時，向量和關鍵字都對不上
# 來源：課程 EDM 改寫的題庫（勞務採購數量增減超過 5%，條文寫「逾百分之五」）
RE_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*[%％]")
CN_DIGITS = "零一二三四五六七八九"


def int_to_cn(n):
    """0～999 的整數轉成條文寫法：16 → 十六、25 → 二十五、100 → 一百、105 → 一百零五"""
    if n < 10:
        return CN_DIGITS[n]
    if n < 20:
        return "十" + (CN_DIGITS[n % 10] if n % 10 else "")
    if n < 100:
        return CN_DIGITS[n // 10] + "十" + (CN_DIGITS[n % 10] if n % 10 else "")
    if n < 1000:
        rest = n % 100
        head = CN_DIGITS[n // 100] + "百"
        if rest == 0:
            return head
        if rest < 10:
            return head + "零" + CN_DIGITS[rest]
        return head + (CN_DIGITS[rest // 10] + "十" + (CN_DIGITS[rest % 10] if rest % 10 else ""))
    return str(n)


def percent_to_cn(m):
    num = m.group(1)
    whole, _, frac = num.partition(".")
    if int(whole) >= 1000:
        return m.group(0)
    text = int_to_cn(int(whole))
    if frac:
        text += "點" + "".join(CN_DIGITS[int(d)] for d in frac)
    return "百分之" + text


def normalize_query(text):
    """「5%」「2.5％」換成「百分之五」「百分之二點五」，和條文寫法一致；其他字不動"""
    return RE_PERCENT.sub(percent_to_cn, text or "")


# ---------------------------------------------------------------- 金額與級距（固定規則，不靠模型心算）
# 門檻：工程會 111.12.23 工程企字第1110100798號令（112.1.1 生效）；巨額：投標廠商資格與特殊或巨額採購認定標準第8條
SMALL, NOTICE_AMT = 150_000, 1_500_000
AUDIT = {"工程": 50_000_000, "財物": 50_000_000, "勞務": 10_000_000}
HUGE = {"工程": 200_000_000, "財物": 100_000_000, "勞務": 20_000_000}
TYPE_WORDS = {
    "工程": ["工程", "施工", "營建", "營繕", "裝修", "修繕", "土木", "建築"],
    "財物": ["財物", "購買", "購置", "設備", "硬體", "軟體授權", "授權", "物品", "租賃", "租用", "買"],
    "勞務": ["勞務", "委託", "研究", "研發", "服務", "顧問", "維護", "維修", "訓練", "外包", "委外", "規劃", "開發"],
}
RE_AMOUNT_TOPIC = re.compile(r"金額|級距|門檻|公告金額|查核金額|小額|巨額|多少錢|預算|萬元|億元")
RE_AMT_DIGIT = re.compile(r"(\d[\d,，]*(?:\.\d+)?)\s*(千|百)?\s*(億|萬)?\s*(元)?")
RE_AMT_CN = re.compile(r"([零一二兩三四五六七八九十百千]+)\s*(億|萬)\s*(元)?")


def parse_amounts(text):
    """抓出問題裡的金額（元），最多 3 個；數字後面要有「萬」「億」或「元」才算，避免把條號當金額"""
    found = []
    for m in RE_AMT_DIGIT.finditer(text):
        num, mid, unit, yuan = m.groups()
        if not unit and not yuan:
            continue
        v = float(num.replace(",", "").replace("，", ""))
        v *= {"千": 1000, "百": 100, None: 1}[mid] * {"億": 1e8, "萬": 1e4, None: 1}[unit]
        found.append(int(round(v)))
    for m in RE_AMT_CN.finditer(text):
        if not any(c in m.group(1) for c in "一二兩三四五六七八九"):
            continue                       # 「千萬不要」這種不是金額
        found.append(cn_number(m.group(1)) * {"億": 100_000_000, "萬": 10_000}[m.group(2)])
    out = []
    for v in found:
        if v > 0 and v not in out:
            out.append(v)
    return out[:3]


def guess_types(text):
    return [t for t, words in TYPE_WORDS.items() if any(w in text for w in words)]


def fmt_amount(v):
    if v >= 100_000_000:
        return f"{v / 100_000_000:g} 億元"
    if v >= 10_000:
        return f"{v / 10_000:g} 萬元"
    return f"{v:,} 元"


def tier_of(amount, ptype):
    """回傳（級距說明, 相關條文 id）"""
    if amount <= SMALL:
        return "小額採購（15 萬元以下），屬未達公告金額", ["A0030067-5", "A0030057-47"]
    if amount < NOTICE_AMT:
        return "未達公告金額（150 萬元），但超過公告金額十分之一（15 萬元）", ["A0030057-49", "A0030067-2"]
    parts, ids = ["公告金額（150 萬元）以上"], ["A0030057-19", "A0030057-13"]
    if amount >= AUDIT[ptype]:
        parts.append(f"查核金額（{ptype} {fmt_amount(AUDIT[ptype])}）以上")
        ids.append("A0030057-12")
    else:
        parts.append(f"未達查核金額（{ptype} {fmt_amount(AUDIT[ptype])}）")
    if amount >= HUGE[ptype]:
        parts.append(f"屬巨額採購（{ptype} {fmt_amount(HUGE[ptype])}以上）")
        ids.append("A0030099-8")
    else:
        parts.append(f"不是巨額採購（{ptype}門檻 {fmt_amount(HUGE[ptype])}）")
    return "、".join(parts), ids


# ---------------------------------------------------------------- 主體
class LawRAG:
    def __init__(self, corpus, vecs, client, llm_model="gpt-6-luna", reasoning_effort="low",
                 top_k=5, features=DEFAULT_FEATURES, embed_model=EMBED_MODEL):
        self.corpus = corpus
        self.by_id = {r["id"]: r for r in corpus}
        self.ids = [r["id"] for r in corpus]
        self.vecs = np.asarray(vecs, dtype=np.float32)
        if len(self.vecs) != len(self.ids):
            raise ValueError(f"向量 {len(self.vecs)} 筆和語料 {len(self.ids)} 條對不起來")
        self.client = client
        self.llm_model = llm_model
        self.reasoning_effort = reasoning_effort
        self.top_k = int(top_k)
        self.features = parse_features(features)
        self.embed_model = embed_model
        self.version = corpus[0].get("corpus_version", "unknown")
        self.sha = corpus_sha(corpus)
        self.laws = law_list(corpus)
        # 法規名稱與常見簡稱 → 代碼；顯示用的短名稱
        self.law_code = {r["law_name"]: r["law_code"] for r in corpus}
        self.law_code.update({"施行細則": RULES, "細則": RULES, "本法": PARENT, "採購法": PARENT})
        self.law_short = {law["code"]: law["name"] for law in self.laws}
        self.law_short.update({RULES: "施行細則", NOTICE: "工程會金額令"})
        num = r"(\d+|[一二三四五六七八九十百零〇]+)"
        names = sorted((n for n, c in self.law_code.items() if c != NOTICE), key=len, reverse=True)
        self.re_cite = re.compile("(" + "|".join(map(re.escape, names)) + r")\s*第\s*" + num
                                  + r"(?:\s*-\s*(\d+))?\s*[條點](?:之" + num + ")?")
        self.re_more = re.compile(r"(?:\s*第\s*\S{1,4}?\s*[項款目])*\s*(?:、|，|,|及|與|和|或)\s*第\s*" + num
                                  + r"(?:\s*-\s*(\d+))?\s*[條點](?:之" + num + ")?")
        self.unit = {law["code"]: law["unit"] for law in self.laws}
        self.re_notice = re.compile(r"工程會金額令|金額令|查核金額、公告金額及中央機關小額採購金額")
        subs = [law["name"] for law in self.laws
                if law["code"] not in (PARENT, RULES, NOTICE) and law["level"] not in ("行政規則", "法律")]
        others = [law["name"] + (f"（{law['partial']}）" if law["partial"] else "") for law in self.laws
                  if law["level"] == "法律" and law["code"] != PARENT]
        admin = [law["name"] for law in self.laws if law["level"] == "行政規則"]
        self.scope = (f"政府採購法、政府採購法施行細則、{len(subs)} 部子法（{'、'.join(subs)}），"
                      + (f"行政規則{'、'.join(admin)}（以「點」編號），" if admin else "")
                      + (f"不屬採購法規的{'、'.join(others)}，" if others else "")
                      + "以及工程會金額令（查核金額、公告金額、中央機關小額採購金額，民國112年1月1日生效）。")
        self.system_prompt = SYSTEM_PROMPT.replace("{scope}", self.scope)
        # 同文合併：不同法規裡文字完全相同的條文（例如專業服務、資訊服務兩部評選辦法的議價條文）
        groups = {}
        for r in corpus:
            groups.setdefault(re.sub(r"\s+", "", r["text"]), []).append(r["id"])
        self.twins = {i: [j for j in g if j != i] for g in groups.values() if len(g) > 1 for i in g}

    def variant(self, **changes):
        """同一份語料和向量、換設定的副本，用來比較功能開關，例如 rag.variant(features="amount,tier")"""
        other = copy.copy(self)
        for k, v in changes.items():
            setattr(other, k, parse_features(v) if k == "features" else v)
        return other

    def settings(self):
        """寫進 log 的設定欄位"""
        return {"top_k": self.top_k, "embed_model": self.embed_model, "llm_model": self.llm_model,
                "reasoning_effort": self.reasoning_effort, "prompt_version": PROMPT_VERSION,
                "corpus_version": self.version, "corpus_sha": self.sha,
                "features": ",".join(sorted(self.features)), "core_version": CORE_VERSION}

    # ---- 檢索
    def embed(self, text):
        resp = self.client.embeddings.create(model=self.embed_model, input=[text])
        return normalize(resp.data[0].embedding)

    def twins_of(self, cid):
        """和這條文字完全相同的其他條文（dedup 開啟時才算）"""
        return self.twins.get(cid, []) if "dedup" in self.features else []

    def covered(self, ids):
        """已經在參考條文裡的 id，加上和它們同文的條文"""
        out = set(ids)
        for cid in ids:
            out.update(self.twins_of(cid))
        return out

    def search(self, query_vec, k):
        """取前 k 名；dedup 開啟時，同文的條文只佔一格（取分數最高的那條當代表）"""
        scores = self.vecs @ query_vec
        out, taken = [], set()
        for i in np.argsort(-scores):
            cid = self.ids[i]
            if cid in taken:
                continue
            out.append((cid, float(scores[i])))
            taken.add(cid)
            taken.update(self.twins_of(cid))
            if len(out) >= k:
                break
        return out

    def decompose(self, question):
        resp = call_llm(self.client, self.llm_model,
                        [{"role": "system", "content": DECOMPOSE_PROMPT}, {"role": "user", "content": question}],
                        self.reasoning_effort)
        lines = [re.sub(r"^[\s\-\d.、）)]+", "", l).strip()
                 for l in (resp.choices[0].message.content or "").splitlines()]
        return [l for l in lines if l and l != question][:3], getattr(resp, "usage", None)

    def retrieve(self, question):
        """回傳（檢索結果, 子問題, 拆題用的 usage）。拆題時每個子問題取前 3 名，合併後去重"""
        if "decompose" not in self.features:
            return self.search(self.embed(question), self.top_k), [], None
        subs, usage = self.decompose(question)
        resp = self.client.embeddings.create(model=self.embed_model, input=[question] + subs)
        vecs = [normalize(d.embedding) for d in resp.data]
        hits = self.search(vecs[0], self.top_k)
        seen = self.covered([cid for cid, _ in hits])
        for v in vecs[1:]:
            for cid, sc in self.search(v, 3):
                if cid not in seen:
                    hits.append((cid, sc))
                    seen.update(self.covered([cid]))
        return hits[:self.top_k + 3], subs, usage

    # ---- 檢索以外另外帶入的條文
    def amount_context(self, question):
        """回傳（級距說明文字, [(條文 id, 帶入原因)]）"""
        extras, lines = [], []
        amounts = parse_amounts(question)
        if "amount" in self.features and (amounts or RE_AMOUNT_TOPIC.search(question)):
            extras.append((f"{NOTICE}-1", "金額門檻"))
            if "巨額" in question:
                extras.append(("A0030099-8", "巨額採購門檻"))
        if "tier" in self.features and amounts:
            types = guess_types(question)
            extras.append(("A0030057-7", "採購種類的定義"))   # 級距說明要求依第7條確認種類，條文要一起給
            for amt in amounts:
                for t in (types or list(AUDIT)):
                    desc, ids = tier_of(amt, t)
                    lines.append(f"- {fmt_amount(amt)}的{t}採購：{desc}")
                    extras += [(i, "金額級距相關") for i in ids]
            lines.append("- 採購種類：" + ("從問題字面猜的「" + "、".join(types) + "」，請依政府採購法第7條確認"
                                            if types else "問題沒寫，三種都列出，請依政府採購法第7條判斷"))
            lines.append("- 採購金額怎麼算（例如後續擴充要計入、分批要合計）見施行細則第6條")
            extras.append(("A0030058-6", "採購金額的算法"))
        return "\n".join(lines), extras

    def xref_extras(self, hits):
        """順著檢索到的條文的引用關係補條文：子法引用本法、細則引用本法、條文引用同法其他條"""
        out = []
        for cid, _ in hits:
            r = self.by_id[cid]
            for t in r.get("refs_external", []) + r.get("refs_internal", []):
                if t in self.by_id and t != cid:
                    out.append((t, f"被{self.label_of(cid)}引用"))
        return out

    def keyword_extras(self, question):
        q = question or ""
        out = [(cid, why) for pattern, ids, why in KEYWORD_RULES if pattern.search(q) for cid in ids]
        return out + [(cid, why) for pattern, ids, why, _ in TERM_RULES if pattern.search(q) for cid in ids]

    def term_note(self, question):
        """用語對照的說明（kw 開啟、問題用到實務說法時才有），放進參考條文最後"""
        if "kw" not in self.features:
            return ""
        return "\n".join(f"- {note}" for pattern, _, _, note in TERM_RULES if pattern.search(question or ""))

    def build_extras(self, question, hits):
        tier_note, extras = self.amount_context(question)
        if "kw" in self.features:
            extras = self.keyword_extras(question) + extras     # 放最前面，不會被金額相關的條文擠掉
        if "xref" in self.features:
            extras += self.xref_extras(hits)[:20]
        taken, out, n_xref = self.covered([cid for cid, _ in hits]), [], 0
        for cid, why in extras:
            if cid in taken or cid not in self.by_id:
                continue
            if why.startswith("被"):
                if n_xref >= XREF_MAX:
                    continue
                n_xref += 1
            out.append((cid, why))
            taken.update(self.covered([cid]))
            if len(out) >= EXTRA_MAX:
                break
        return tier_note, out

    def same_text_note(self, cid):
        tw = self.twins_of(cid)
        return f"【與{'、'.join(self.label_of(t) for t in tw)}文字相同】" if tw else ""

    def format_context(self, hits, extras=(), tier_note="", term_note=""):
        b = self.by_id
        parts = [f"[{i}] {b[cid]['breadcrumb']}（{cid}）{self.same_text_note(cid)}\n{b[cid]['text']}"
                 for i, (cid, _) in enumerate(hits, 1)]
        for j, (cid, why) in enumerate(extras, len(hits) + 1):
            parts.append(f"[{j}] {b[cid]['breadcrumb']}（{cid}）【補充：{why}】{self.same_text_note(cid)}\n{b[cid]['text']}")
        text = "\n\n".join(parts)
        if tier_note:
            text += "\n\n【程式計算的金額級距】\n" + tier_note
        if term_note:
            text += "\n\n【用語對照】\n" + term_note
        return text

    # ---- 引用
    def extract_citations(self, text):
        """抓出回答裡標的條號，轉成語料 id；「最有利標評選辦法第5條、第12條」的第二條也算"""
        text = text or ""
        found = []
        for m in self.re_cite.finditer(text):
            code = self.law_code[m.group(1)]
            parts = [(m.group(2), m.group(3) or m.group(4))]
            pos = m.end()
            while True:
                more = self.re_more.match(text, pos)
                if not more:
                    break
                parts.append((more.group(1), more.group(2) or more.group(3)))
                pos = more.end()
            for k, (main, sub) in enumerate(parts):
                found.append((m.start(), k, f"{code}-{cn_number(main)}" + (f"-{cn_number(sub)}" if sub else "")))
        for m in self.re_notice.finditer(text):
            found.append((m.start(), 0, f"{NOTICE}-1"))
        cited = []
        for _, _, cid in sorted(found):
            if cid not in cited:
                cited.append(cid)
        return cited

    def label_of(self, cid):
        code, _, art = cid.partition("-")
        if code == NOTICE:
            return self.law_short[NOTICE]
        return f"{self.law_short.get(code, code)}第{art}{self.unit.get(code, '條')}"

    # ---- 一題從頭到尾
    def answer(self, question, out=None):
        """回答一題，結果寫進 out（dict）並回傳。中途出錯會先把已完成的部分寫進 out 再往外丟例外"""
        out = {} if out is None else out
        t0 = time.time()
        query = normalize_query(question)        # 找條文用；回答時模型看到的仍是原題
        hits, subs, dec_usage = self.retrieve(query)
        tier_note, extras = self.build_extras(query, hits)
        term_note = self.term_note(query)
        t1 = time.time()
        ids = self.covered([cid for cid, _ in hits] + [cid for cid, _ in extras])
        merged = [[cid] + self.twins_of(cid) for cid, _ in list(hits) + list(extras) if self.twins_of(cid)]
        out.update({
            "merged": merged,
            "merged_ids": "；".join("=".join(g) for g in merged),
            "extras": [{"id": cid, "why": why} for cid, why in extras],
            "added_ids": " ".join(cid for cid, _ in extras),
            "added_reasons": "；".join(f"{cid}:{why}" for cid, why in extras),
            "tier_note": tier_note,
            "term_note": term_note,
            "query_norm": query if query != question else "",
            "subqueries": " ／ ".join(subs),
            "retrieved": [{"rank": i, "id": cid, "score": round(s, 4)} for i, (cid, s) in enumerate(hits, 1)],
            "retrieved_ids": " ".join(cid for cid, _ in hits),
            "retrieved_scores": " ".join(f"{s:.4f}" for _, s in hits),
            "top1_score": round(hits[0][1], 4),
            "sec_retrieval": round(t1 - t0, 2)})
        user_msg = (f"系統找到的參考條文（使用者看不到這一段）：\n\n"
                    f"{self.format_context(hits, extras, tier_note, term_note)}\n\n使用者的問題：{question}")
        resp = call_llm(self.client, self.llm_model,
                        [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user_msg}],
                        self.reasoning_effort)
        t2 = time.time()
        answer = (resp.choices[0].message.content or "").strip()
        cited = self.extract_citations(answer)
        usage = getattr(resp, "usage", None)

        def tok(u, name):
            return (getattr(u, name, 0) or 0) if u is not None else 0
        out.update({
            "answer": answer,
            "cited_ids": " ".join(cited),
            "cited_not_in_context": " ".join(c for c in cited if c not in ids and c in self.by_id),
            "cited_not_in_corpus": " ".join(c for c in cited if c not in self.by_id),
            "sec_llm": round(t2 - t1, 2), "sec_total": round(t2 - t0, 2),
            "tokens_in": tok(usage, "prompt_tokens") + tok(dec_usage, "prompt_tokens"),
            "tokens_out": tok(usage, "completion_tokens") + tok(dec_usage, "completion_tokens")})
        return out
