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
assert f"{len(rag.laws) - 4} 部子法" in rag.system_prompt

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
assert "行政規則採購契約要項（以「點」編號）" in rag.scope and "14 部子法" in rag.scope, rag.scope

print("rag_core tests passed")
