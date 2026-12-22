"""rag_core 不需要 API 的部分：金額解析、級距、引用解析、補條文。執行：python3 tests/test_rag_core.py"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import rag_core as core  # noqa: E402

corpus = [json.loads(l) for l in open(os.path.join(ROOT, core.CORPUS_FILE), encoding="utf-8")]
rag = core.LawRAG(corpus, np.eye(len(corpus), 8, dtype=np.float32) + 1e-3, client=None)

# 金額解析
assert core.parse_amounts("委託研究案 500 萬元") == [5_000_000]
assert core.parse_amounts("1.2億的工程") == [120_000_000]
assert core.parse_amounts("2,000,000元") == [2_000_000]
assert core.parse_amounts("五百萬的委託研究") == [5_000_000]
assert core.parse_amounts("5千萬") == [50_000_000]
assert core.parse_amounts("千萬不要違規，第22條在講什麼") == []

# 級距（邊界：公告金額、查核金額、巨額都是「以上」；小額是「以下」）
assert core.tier_of(150_000, "勞務")[0].startswith("小額採購")
assert core.tier_of(150_001, "勞務")[0].startswith("未達公告金額")
assert core.tier_of(1_500_000, "勞務")[0].startswith("公告金額（150 萬元）以上")
assert "查核金額（勞務 1000 萬元）以上" in core.tier_of(10_000_000, "勞務")[0]
assert "未達查核金額（財物 5000 萬元）" in core.tier_of(10_000_000, "財物")[0]
assert "屬巨額採購" in core.tier_of(20_000_000, "勞務")[0]
assert "不是巨額採購" in core.tier_of(99_999_999, "財物")[0]

# 引用解析
ans = ("（工程會金額令）（最有利標評選辦法第5條、第12條第1項）（政府採購法第7條）（施行細則第六條）"
       "（押標金保證金暨其他擔保作業辦法第33條之1）（政府採購法第999條）")
assert rag.extract_citations(ans) == ["PCC1110100798-1", "A0030080-5", "A0030080-12", "A0030057-7",
                                      "A0030058-6", "A0030079-33-1", "A0030057-999"], rag.extract_citations(ans)
assert rag.label_of("A0030080-5") == "最有利標評選辦法第5條"
assert rag.label_of("PCC1110100798-1") == "工程會金額令"

# 補條文：500 萬勞務要帶入金額令、第19條、第13條、細則第6條
note, extras = rag.build_extras("委託研究案 500 萬元要怎麼招標？", [("A0030057-1", 0.5)])
ids = [cid for cid, _ in extras]
for need in ["PCC1110100798-1", "A0030057-7", "A0030057-19", "A0030057-13", "A0030058-6"]:
    assert need in ids, (need, ids)
assert "500 萬元的勞務採購：公告金額（150 萬元）以上、未達查核金額（勞務 1000 萬元）" in note
assert len(extras) <= core.EXTRA_MAX

# 換功能開關的副本不影響原本的
plain = rag.variant(features="")
assert plain.build_extras("委託研究案 500 萬元", [("A0030057-1", 0.5)]) == ("", [])
assert "tier" in rag.features

# 資料範圍從語料產生，不會跟收錄的法規對不上
assert "機關委託資訊服務廠商評選及計費辦法" in rag.system_prompt and "{scope}" not in rag.system_prompt
assert f"{len(rag.laws) - 5} 部子法" in rag.system_prompt      # 扣掉本法、細則、金額令、契約要項、資通安全管理法

# v4 新收的三部可以被引用解析
ans4 = "（招標期限標準第2條）（共同投標辦法第4條）（採購人員倫理準則第7條）（招標期限標準第4-1條）"
assert rag.extract_citations(ans4) == ["A0030093-2", "A0030064-4", "A0030095-7", "A0030093-4-1"], \
    rag.extract_citations(ans4)

# 同文合併：文字完全相同的條文只佔一格，log 記下合併了哪些
assert "A0030078-11" in rag.twins["A0030076-8"]
idx = {cid: i for i, cid in enumerate(rag.ids)}
vecs = np.full((len(corpus), 4), 0.01, dtype=np.float32)
q = np.array([1, 0, 0, 0], dtype=np.float32)
for rank, cid in enumerate(["A0030076-8", "A0030078-11", "A0030057-1", "A0030057-2", "A0030057-3",
                            "A0030057-4", "A0030057-5"]):
    vecs[idx[cid]] = [1 - rank * 0.01, 0.1, 0, 0]
dd = core.LawRAG(corpus, vecs, client=None)
hits = [cid for cid, _ in dd.search(q, 5)]
assert hits == ["A0030076-8", "A0030057-1", "A0030057-2", "A0030057-3", "A0030057-4"], hits
nodd = dd.variant(features="amount,xref,tier")
assert [cid for cid, _ in nodd.search(q, 5)][:2] == ["A0030076-8", "A0030078-11"]
assert "A0030078-11" in dd.covered(["A0030076-8"]) and "A0030078-11" not in nodd.covered(["A0030076-8"])
ctx = dd.format_context([("A0030076-8", 0.9)])
assert "【與機關委託資訊服務廠商評選及計費辦法第11條文字相同】" in ctx, ctx[:200]
_, ex = dd.build_extras("議價", [("A0030078-12", 0.9)])
assert "A0030076-9" not in [cid for cid, _ in ex]       # 同文的不會再被當補充條文帶進來

# v5 行政規則以「點」編號
ans5 = "依採購契約要項第45點，逾期違約金上限為契約價金總額百分之二十（採購契約要項第四十六點、第47點）。"
assert rag.extract_citations(ans5) == ["PCC0880525-45", "PCC0880525-46", "PCC0880525-47"], rag.extract_citations(ans5)
assert rag.label_of("PCC0880525-45") == "採購契約要項第45點"
assert rag.label_of("A0030057-22") == "政府採購法第22條"
assert "行政規則採購契約要項（以「點」編號）" in rag.scope and "19 部子法" in rag.scope, rag.scope

# v6 新增三部子法：條數、章名、引用解析、交叉引用
n6 = {}
for r in corpus:
    n6[r["law_code"]] = n6.get(r["law_code"], 0) + 1
assert len(corpus) == 627 and (n6["A0030065"], n6["A0030066"], n6["A0030105"]) == (23, 7, 25), (len(corpus), n6)
assert rag.by_id["A0030105-6"]["breadcrumb"] == "電子採購作業辦法 第二章 招標決標 第 6 條"
assert rag.by_id["A0030105-24"]["chapter_title"] == "附則"
assert rag.extract_citations("依中央機關未達公告金額採購監辦辦法第2條、電子採購作業辦法第十條") == \
    ["A0030066-2", "A0030105-10"]
assert rag.by_id["A0030066-6"]["refs_external"] == ["A0030083-4", "A0030083-7", "A0030083-8"]
assert "A0030065-14" in rag.by_id["PCC0880525-75"]["refs_external"]     # 契約要項第75點原本指向語料外，現在連得到

# v7 新增兩部子法（陸資、外國廠商、國家安全採購）：條數、第 7-1 條、各款指向本法、本法第 17 條被引用
assert (n6["A0030314"], n6["A0030072"]) == (6, 9), n6
assert "大陸地區廠商參與各機關採購，準用外國廠商之規定" in rag.by_id["A0030072-7-1"]["text"]
assert rag.label_of("A0030072-7-1") == "外國廠商參與非條約協定採購處理辦法第7-1條", rag.label_of("A0030072-7-1")
assert rag.by_id["A0030072-6"]["refs_external"] == ["A0030057-21", "A0030057-37", "A0030057-57"]
assert rag.by_id["A0030072-6"]["refs_internal"] == []
assert {"A0030314-1", "A0030072-1", "A0030072-7"} <= set(rag.by_id["A0030057-17"]["referenced_by"])
assert rag.extract_citations("依機關辦理涉及國家安全採購之廠商資格限制條件及審查作業辦法第2條") == ["A0030314-2"]
assert all(r["corpus_version"] == "v8" for r in corpus)


# 關鍵字補條文（12/8 部門試用的真實問題）
def kw_ids(q):
    return [cid for cid, _ in rag.build_extras(q, [("A0030057-1", 0.5)])[1]]
assert kw_ids("公開招標一定要三家廠商參與第一投標嗎?")[:2] == ["A0030057-48", "A0030058-55"]
assert "A0030057-48" in kw_ids("第一次開標流標了怎麼辦")
assert "A0030057-7" in kw_ids("雲端服務是勞務採購還是財務採購")
assert "A0030057-7" in kw_ids("軟體授權屬於哪一種採購？")
for q in ["什麼樣的採購適用分批辦理?", "最有利標的評選項目可以包含哪些？",
          "同一家廠商可以投兩個標嗎", "減價收受是什麼"]:
    assert not rag.keyword_extras(q), (q, rag.keyword_extras(q))
# 限制性招標的三題（12/8、12/11 真實問題）在 v2.13 起改為會觸發「限制性招標」規則，見檔尾
# 有金額時，關鍵字帶入的條文排在前面，不會被級距條文擠掉
ids = kw_ids("2000 萬財物公開招標，第一次未滿三家流標，第二次要注意什麼")
assert ids[0] == "A0030057-48" and len(ids) <= core.EXTRA_MAX, ids
assert "kw" not in rag.variant(features="amount,xref,tier,dedup").features

# v2.10：投標家數的其他問法也帶第 48 條
for q in ["公開招標要幾家廠商投標才能開標", "投標家數不足怎麼辦", "只有兩家投標可以開標嗎？"]:
    assert kw_ids(q)[:2] == ["A0030057-48", "A0030058-55"], q
# 報價、未達公告金額一律帶金額令；問報價單再帶採購法第 49 條、未達公告金額招標辦法第 2 條
assert kw_ids("那些採購性質..可以公開徵求或提供報價單就可以")[:3] == \
    ["PCC1110100798-1", "A0030057-49", "A0030067-2"]
assert "PCC1110100798-1" in kw_ids("未達公告金額的採購可以用哪些方式招標？")
assert [cid for cid, _ in rag.keyword_extras("廠商報價高於底價怎麼辦")] == ["PCC1110100798-1"]
# 用語對照：減項 → 契約變更、減賬，帶入採購契約要項第 32、24、20 點，並給模型對照說明
for q in ["詢問有關減項交貨", "採購設備,因部份項目無法履約,提出減項交貨的方式有什麼?", "採購設備部分項目要減少數量，價金怎麼算"]:
    assert kw_ids(q)[:3] == ["PCC0880525-32", "PCC0880525-24", "PCC0880525-20"], q
    assert "契約變更" in rag.term_note(q) and "減賬" in rag.term_note(q)
assert rag.term_note("雲端服務是勞務採購還是財務採購") == ""
assert rag.variant(features="amount,xref,tier,dedup").term_note("詢問有關減項交貨") == ""
assert "【用語對照】" in rag.format_context([("A0030057-1", 0.5)], term_note="- 測試")
assert "【用語對照】" not in rag.format_context([("A0030057-1", 0.5)])
assert "10. 有【用語對照】時" in rag.system_prompt

# 找不到不等於沒有規定
assert "這次找到的條文沒有提到這一點" in rag.system_prompt and "提供的條文沒有規定這一點" not in rag.system_prompt

# v2.11（p9）：參考條文不是使用者提供的；例外和但書要寫進結論
assert "只能根據使用者提供的參考條文" not in rag.system_prompt
assert "使用者看不到" in rag.system_prompt and "不要寫「你提供的條文」" in rag.system_prompt
assert "11. 條文有「除……外」" in rag.system_prompt

# v2.11（c8）：百分比換成條文寫法，只用在找條文
assert core.normalize_query("勞務採購數量增減超過 5%，可以調整價金嗎？") == "勞務採購數量增減超過 百分之五，可以調整價金嗎？"
assert core.normalize_query("逾10％") == "逾百分之十"
assert core.normalize_query("16%、25%、50%、100%、105%") == "百分之十六、百分之二十五、百分之五十、百分之一百、百分之一百零五"
assert core.normalize_query("2.5%") == "百分之二點五"
assert core.normalize_query("超過底價 4% 未逾 8%") == "超過底價 百分之四 未逾 百分之八"
for q in ["勞務採購的查核金額和公告金額各是多少？", "500 萬勞務採購可以限制性招標對吧", "第 22 條第 1 項第 7 款", ""]:
    assert core.normalize_query(q) == q, q
# 換完不會被當成金額
assert core.parse_amounts(core.normalize_query("增減超過 5%")) == []
# 語料裡的百分比寫法都對得上：抽出每個「百分之○○」，轉回數字再轉回去要一樣
import re  # noqa: E402
for t in {m for r in corpus for m in re.findall(r"百分之([零一二三四五六七八九十百]+)", r["text"])}:
    assert core.normalize_query(f"{core.cn_number(t)}%") == f"百分之{t}", t

# v2.13（c9）：「陸資」對到大陸地區廠商與國安採購辦法
for q in ["可以限制陸資廠商或大陸地區產品參與投標嗎？", "中資公司可以投標嗎", "涉及國安的採購能不能限制廠商", "大陸製的設備可以買嗎"]:
    got = [cid for cid, _ in rag.keyword_extras(q)]
    assert {"A0030072-7-1", "A0030314-2", "A0030057-17"} <= set(got), (q, got)
    assert "大陸地區廠商" in rag.term_note(q), q
for q in ["勞務採購的查核金額和公告金額各是多少？", "外國公司可以投標嗎", "國內廠商資格怎麼訂"]:
    assert "A0030314-2" not in [cid for cid, _ in rag.keyword_extras(q)], q

# v2.13：限制性招標、不經公告程序
for q in ["限制性招標的所有應該知道、注意事項，金額、執行方式等等", "不經公告程序廠商如何知道此項招標資訊", "公開招標及限制限招標..差別在那裏?",
          "500 萬勞務採購可以限制性招標對吧", "既然不用公告，限制性招標的需求說明書可以提供給廠商嗎？", "500 萬勞務採購可以限招嗎"]:
    got = [cid for cid, _ in rag.keyword_extras(q)]
    assert {"A0030057-18", "A0030058-23-1", "A0030067-2"} <= set(got), (q, got)
for q in ["可以限制陸資廠商或大陸地區產品參與投標嗎？"]:
    assert "A0030058-23-1" not in [cid for cid, _ in rag.keyword_extras(q)], q

# v8 新增資通安全管理法第 10、11 條：不算子法，資料範圍寫明只收兩條，引用解析得到
assert n6["A0030297"] == 2 and rag.by_id["A0030297-10"]["law_level"] == "法律", n6
assert "19 部子法" in rag.scope and "不屬採購法規的資通安全管理法（只收第 10、11 條）" in rag.scope, rag.scope
assert rag.extract_citations("（資通安全管理法第11條）（資通安全管理法第十條第1項）") == ["A0030297-11", "A0030297-10"]
assert "A0030297-14" not in rag.by_id                # 第 11 條提到第十四條，沒有收，引用到時畫面會提醒

# v2.14（c10）：驗收時的 3% → 保固保證金（12/22 真實問題，三種問法都沒找到）
for q in ["減價驗收的3%要怎麼算，(驗收款項目中有一個3%的東西)", "驗收時是否有類似手續費之類的 3% 費用", "驗收過程中，是否有任何費用為 3%",
          "尾款要扣 3 趴是什麼", "保固金要怎麼算"]:
    nq = core.normalize_query(q)
    assert kw_ids(nq)[:3] == ["A0030079-25", "A0030079-24", "A0030079-28"], (q, kw_ids(nq))
    assert "保固保證金" in rag.term_note(nq) and "沒有寫減價收受後" in rag.term_note(nq), q
for q in ["資訊服務案預付款可以付 30% 嗎", "驗收時可以先付百分之三十嗎", "國內廠商標價優惠 3% 是什麼", "減價收受是什麼", "驗收要找誰會驗"]:
    assert "A0030079-25" not in [cid for cid, _ in rag.keyword_extras(core.normalize_query(q))], q

# v2.14：中國廠牌 → 危害國家資通安全產品；委外的資安要求 → 資通安全管理法第 10 條
for q in ["資訊服務案可以禁止廠商使用中國廠牌的設備或軟體嗎？", "陸製軟體可以買嗎", "大陸地區產品可以用嗎", "可以限制陸資廠商或大陸地區產品參與投標嗎？"]:
    assert {"A0030297-11", "A0030057-17"} <= set(kw_ids(q)), (q, kw_ids(q))
    assert "危害國家資通安全產品" in rag.term_note(q), q
for q in ["登陸系統的採購屬於哪一種", "中資公司可以投標嗎", "外國公司可以投標嗎"]:
    assert "A0030297-11" not in kw_ids(q), q
for q in ["資訊系統委外，對廠商的資安有什麼要求？", "契約要寫哪些資安條款"]:
    assert "A0030297-10" in kw_ids(q), q
for q in ["委外開發的系統，著作財產權歸誰？", "資訊服務案怕引來低價搶標，決標方式可以怎麼選？"]:
    assert "A0030297-10" not in kw_ids(q), q

# v2.15（c11）：評分及格最低標 → 施行細則第 64-2 條（12/21 真實問題兩題都沒找到）
for q in ["限制性招標 vs 評分最低標", "評分及格那是什麼", "評分及格最低標怎麼辦理", "最低標可以先評分嗎"]:
    got = kw_ids(q)
    assert {"A0030058-64-2", "A0030057-52"} <= set(got) and len(got) <= core.EXTRA_MAX, (q, got)
    assert "合格分數" in rag.term_note(q) and "決標方式" in rag.term_note(q), q
for q in ["最有利標的合格分數怎麼訂", "最低標標價偏低怎麼辦", "評選委員沒寫理由就給某家最高分，有什麼問題？",
          "最有利標評選，價格最多可以占幾分？廠商簡報呢？", "評選項目和配分要怎麼訂，才分得出廠商好壞？"]:
    assert "A0030058-64-2" not in [cid for cid, _ in rag.keyword_extras(q)], q

print("rag_core tests passed")
