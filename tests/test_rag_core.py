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
assert f"{len(rag.laws) - 3} 部子法" in rag.system_prompt

print("rag_core tests passed")
