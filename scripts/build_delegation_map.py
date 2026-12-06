#!/usr/bin/env python3
"""授權子法地圖：政府採購法哪些條文授權主管機關訂定子法，各對應哪部子法、語料有沒有收

用法：python3 -I scripts/build_delegation_map.py <鏡像 ch 資料夾> <語料版本>
  例：python3 -I scripts/build_delegation_map.py /tmp/mirror_dl/m/ch v4

做法
  1. 從語料裡的政府採購法條文，找出「……由主管機關（會同……）定之／擬訂……發布之／應訂定」的句子
  2. 從 mojLawSplitJSON 鏡像讀工程會主管的現行法規，看各部第 1 條寫「依政府採購法第幾條規定訂定」
  3. 兩邊用條號對起來；鏡像對不到的（例如以行政規則、令或公告訂定者）用 MANUAL 補
輸出
  data/delegation_map.json、data/delegation_map.md
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PARENT = "A0030057"
NOTICE = "PCC1110100798"

RE_CLAUSE_END = re.compile(r"(?:定之|發布之|應訂定採購人員倫理準則)$")
RE_BASIS = re.compile(r"依政府採購法(?:（以下簡稱本法）)?((?:第[一二三四五六七八九十百零]+條(?:之[一二三四五六七八九十]+)?"
                      r"(?:第[一二三四五六七八九十]+項)?(?:第[一二三四五六七八九十]+款)?[、及與]?)+)")
RE_ART = re.compile(r"第([一二三四五六七八九十百零]+)條(?:之([一二三四五六七八九十]+))?")
CN = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

# 不是以「辦法」形式訂定、鏡像裡找不到的：條號 → [(名稱, 語料代碼或 None, 說明)]
MANUAL = {
    "12": [("工程會金額令", NOTICE, "以令訂定查核金額")],
    "13": [("工程會金額令", NOTICE, "以令訂定公告金額")],
    "47": [("工程會金額令", NOTICE, "以令訂定中央機關小額採購金額")],
    "63": [("採購契約要項", "PCC0880525", "工程會行政規則，以「點」編號；各類契約範本另由工程會公告")],
}


def cn2int(s):
    total = num = 0
    for ch in s:
        if ch in CN:
            num = CN[ch]
        elif ch == "十":
            total += (num or 1) * 10
            num = 0
        elif ch == "百":
            total += (num or 1) * 100
            num = 0
    return total + num


def art_no(main, sub):
    return f"{cn2int(main)}" + (f"-{cn2int(sub)}" if sub else "")


def first_text(d):
    for a in d["articles"]:
        if a.get("number") == 100:
            return "".join(c["text"] for c in a["content"])
    return ""


def main():
    mirror_dir, version = sys.argv[1], sys.argv[2]
    corpus = [json.loads(l) for l in open(os.path.join(DATA, f"corpus_{version}.jsonl"), encoding="utf-8")]
    in_corpus = {r["law_code"] for r in corpus}

    # 1. 本法的授權句
    clauses = []
    for r in corpus:
        if r["law_code"] != PARENT:
            continue
        for c in re.split(r"[。；]", r["text"].replace("\n", "")):
            c = c.strip()
            if "主管機關" in c and RE_CLAUSE_END.search(c):
                clauses.append({"article_no": r["article_no"], "clause": c})

    # 2. 鏡像裡工程會法規第 1 條的授權依據
    basis = {}
    for p in sorted(glob.glob(os.path.join(mirror_dir, "A003*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        if d.get("discarded") or "行政院公共工程委員會" not in d.get("category", []):
            continue
        m = RE_BASIS.search(first_text(d))
        if not m:
            continue
        for a in RE_ART.finditer(m.group(1)):
            basis.setdefault(art_no(a.group(1), a.group(2)), []).append(
                (d["name"], d["pcode"], ""))

    # 3. 對起來：一條一列，同條的授權句合在一起
    rows = []
    for c in clauses:
        if rows and rows[-1]["article_no"] == c["article_no"]:
            rows[-1]["clauses"].append(c["clause"])
            continue
        no = c["article_no"]
        targets = MANUAL.get(no, []) + basis.get(no, [])
        rows.append({"article_no": no, "clauses": [c["clause"]],
                     "sublaws": [{"name": n, "code": code, "note": note,
                                  "in_corpus": bool(code and code in in_corpus)}
                                 for n, code, note in targets]})

    known = {(s["code"] or s["name"]): s for r in rows for s in r["sublaws"]}
    n_in = sum(1 for s in known.values() if s["in_corpus"])
    no_match = [r["article_no"] for r in rows if not r["sublaws"]]
    out = {"corpus_version": version, "n_clauses": len(clauses), "n_articles": len(rows),
           "n_sublaws": len(known), "n_in_corpus": n_in,
           "articles_without_match": no_match,
           "rows": rows}
    with open(os.path.join(DATA, "delegation_map.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = [f"# 授權子法地圖（語料 {version}）", "",
             f"政府採購法有 {out['n_articles']} 條、{out['n_clauses']} 句授權主管機關訂定規定；"
             f"對到 {out['n_sublaws']} 部子法或令，語料已收 {n_in} 部。", "",
             "- 授權句：從本法條文抓「由主管機關（會同……）定之」「擬訂……發布之」「應訂定」",
             "- 子法：mojLawSplitJSON 鏡像中工程會主管的現行法規，第 1 條寫明依本法第幾條訂定",
             "- 「對不到」不代表沒有子法：可能由其他機關訂定、以行政規則或公告訂定，或子法第 1 條寫法不同，要再人工查", "",
             "| 本法 | 授權內容 | 子法 | 語料 |", "|---|---|---|---|"]
    for r in rows:
        clause = "；".join(c if len(c) <= 50 else c[:48] + "…" for c in r["clauses"])
        if r["sublaws"]:
            subs = "<br>".join(f"{s['name']}" + (f"（`{s['code']}`）" if s["code"] else "")
                               + (f"：{s['note']}" if s["note"] else "") for s in r["sublaws"])
            mark = "<br>".join("✅ 已收" if s["in_corpus"] else "⬜ 未收" for s in r["sublaws"])
        else:
            subs, mark = "（鏡像中對不到，待人工查）", ""
        lines.append(f"| 第{r['article_no']}條 | {clause} | {subs} | {mark} |")
    missing = sorted((s for s in known.values() if not s["in_corpus"]), key=lambda s: s["code"] or "~")
    lines += ["", "## 未收清單", ""] + [f"- {s['name']}" + (f"（`{s['code']}`）" if s["code"] else "")
                                        for s in missing]
    with open(os.path.join(DATA, "delegation_map.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"授權句 {len(clauses)}、條文 {len(rows)}、子法 {len(known)}、已收 {n_in}；對不到 {no_match}")


if __name__ == "__main__":
    main()
