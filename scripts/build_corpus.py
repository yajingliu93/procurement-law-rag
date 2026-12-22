#!/usr/bin/env python3
"""建構語料：在 v1（政府採購法＋施行細則，236 條）之上加入子法與工程會金額令

用法：python3 scripts/build_corpus.py v3      （版本對應的 raw 檔清單在 data/corpus_manifest.json）

輸入
  data/corpus_v1.jsonl        v1 語料，本法與細則的條文與欄位原樣保留
  data/raw/<代碼>.txt         新增法規原文（全國法規資料庫、行政院公報），格式：
                              "# 欄位=值" 中繼資料、"## 第 X 章 …" 章節、"@ 第 N 條" 條號、其後為條文各行
輸出
  data/corpus_<版本>.jsonl            有效條文
  data/corpus_<版本>_excluded.jsonl   內容只有「（刪除）」的條文
  data/build_report_<版本>.md         建構統計
"""
import glob
import hashlib
import json
import os
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CORPUS_VERSION = sys.argv[1] if len(sys.argv) > 1 else "v3"
LICENSE = "政府資料開放授權條款第1版"

PARENT = "A0030057"      # 政府採購法
RULES = "A0030058"       # 政府採購法施行細則

CN_DIGIT = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
RE_REF = re.compile(r"第([一二三四五六七八九十百零]+)條(?:之([一二三四五六七八九十]+))?")
RE_CHAPTER = re.compile(r"^第\s*([一二三四五六七八九十百]+)\s*章\s*(.*)$")
RE_SECTION = re.compile(r"^第\s*([一二三四五六七八九十百]+)\s*節\s*(.*)$")
RE_ROMAN_CHAPTER = re.compile(r"^([壹貳參肆伍陸柒捌玖拾]+)、\s*(.*)$")              # 行政規則的「壹、總則」
RE_ARTICLE = re.compile(r"^第\s*([0-9]+(?:-[0-9]+)?)\s*[條點]$")      # 行政規則以「點」編號
RE_KUAN = re.compile(r"^[一二三四五六七八九十]+、")
RE_MU = re.compile(r"^（[一二三四五六七八九十]+）")
RE_ANAPHORA = re.compile(r"前(?:項|條|款|目|二項|三項|二款|二條)|同(?:項|條|款)")
RE_LAW_LIKE = re.compile(r"[一-鿿]{2,20}(?:法|條例|規則|辦法|標準|準則)$")
RE_SELF = re.compile(r"(?:本辦法|本準則|本規則|本標準|本細則)$")
RE_PAREN_TAIL = re.compile(r"（[^（）]{0,12}）$")
RE_OTHER_LEAD = re.compile(r"^(?:.*(?:依據|依照|依|符合|違反|或有|或|及|與|、|，|；|。))?(.+)$")
RE_CONTINUE = re.compile(r"^[第一二三四五六七八九十百零項款目、及或與至]*$")

# 條文裡沒寫法規名稱的「第 X 條」，預設指本法規自己；少數條文的前文已說明指的是別部法規，在這裡逐條登記
# 外國廠商參與非條約協定採購處理辦法第 6 條：「不適用本法下列規定：一、第二十一條……」，各款指政府採購法
BARE_REF_TARGET = {"A0030072-6": "A0030057"}


def cn2int(s):
    total, number = 0, 0
    for ch in s.strip():
        if ch in CN_DIGIT:
            number = CN_DIGIT[ch]
        elif ch == "十":
            total += (number if number else 1) * 10
            number = 0
        elif ch == "百":
            total += (number if number else 1) * 100
            number = 0
        else:
            return None
    return total + number


def article_no_of(main, sub):
    m = cn2int(main)
    if m is None:
        return None
    if sub:
        s = cn2int(sub)
        return f"{m}-{s}" if s is not None else None
    return str(m)


def parse_raw(path):
    meta, arts, cur = {}, [], None
    chapter_no = chapter_title = section_no = section_title = None
    with open(path, encoding="utf-8") as f:
        for raw in f.read().split("\n"):
            line = raw.rstrip()
            if line.startswith("# "):
                k, _, v = line[2:].partition("=")
                meta[k.strip()] = v.strip()
            elif line.startswith("## "):
                head = line[3:].strip()
                mc, ms = RE_CHAPTER.match(head) or RE_ROMAN_CHAPTER.match(head), RE_SECTION.match(head)
                if mc:
                    chapter_no, chapter_title = mc.group(1), mc.group(2).strip()
                    section_no = section_title = None
                elif ms:
                    section_no, section_title = ms.group(1), ms.group(2).strip()
                cur = None
            elif line.startswith("@ "):
                label = line[2:].strip()
                ma = RE_ARTICLE.match(label)
                cur = {"article_no": ma.group(1) if ma else "1", "article_label": label,
                       "chapter_no": chapter_no, "chapter_title": chapter_title,
                       "section_no": section_no, "section_title": section_title, "lines": []}
                arts.append(cur)
            elif line.strip() and cur is not None:
                cur["lines"].append(line.strip())
    return meta, arts


def main():
    with open(os.path.join(DATA, "corpus_v1.jsonl"), encoding="utf-8") as f:
        v1 = [json.loads(line) for line in f if line.strip()]

    with open(os.path.join(DATA, "corpus_manifest.json"), encoding="utf-8") as f:
        wanted = json.load(f)[CORPUS_VERSION]
    raws = [os.path.join(DATA, "raw", f"{code}.txt") for code in sorted(wanted)]   # 照檔名排序，和 v2 當初的順序一致
    laws = {}
    for p in raws:
        meta, arts = parse_raw(p)
        laws[meta["pcode"]] = (meta, arts)

    # 法規名稱 → 代碼，用來解析「某某辦法第 X 條」這類跨法規引用
    name_to_code = {"政府採購法施行細則": RULES, "本法施行細則": RULES, "施行細則": RULES,
                    "政府採購法": PARENT, "本法": PARENT}
    for code, (meta, _) in laws.items():
        name_to_code[meta["法規名稱"]] = code
    names_longest_first = sorted(name_to_code, key=len, reverse=True)

    active, excluded = [], []
    for code, (meta, arts) in laws.items():
        name = meta["法規名稱"]
        is_rule = meta.get("編號單位") == "點"                 # 行政規則（採購契約要項）
        is_notice = not code.startswith("A00") and not is_rule
        for a in arts:
            text = "\n".join(a["lines"])
            aid = f"{code}-{a['article_no']}"
            if is_notice:
                breadcrumb = f"工程會令 {name}（111年12月23日工程企字第1110100798號，112年1月1日生效）"
            elif a["chapter_no"] and is_rule:
                breadcrumb = f"{name} {a['chapter_no']}、{a['chapter_title']} {a['article_label']}"
            elif a["chapter_no"]:
                breadcrumb = f"{name} 第{a['chapter_no']}章 {a['chapter_title']} {a['article_label']}"
            else:
                breadcrumb = f"{name} {a['article_label']}"

            refs_ext, refs_int, refs_other, unresolved = [], [], [], []
            last_code, last_end = None, -1
            for m in RE_REF.finditer(text):
                no = article_no_of(m.group(1), m.group(2))
                if not no:
                    continue
                prefix = RE_PAREN_TAIL.sub("", text[max(0, m.start() - 36):m.start()])
                target = None
                for nm in names_longest_first:
                    if prefix.endswith(nm):
                        target = name_to_code[nm]
                        break
                if target is None and RE_SELF.search(prefix):
                    target = code
                lm = RE_LAW_LIKE.search(prefix) if target is None else None
                if lm:
                    other = RE_OTHER_LEAD.match(lm.group(0)).group(1)
                    refs_other.append({"law": other, "article_no": no})
                    last_code, last_end = ("other", other), m.end()
                    continue
                if target is None:
                    gap = text[last_end:m.start()] if last_end >= 0 else None
                    if last_code and gap is not None and RE_CONTINUE.match(gap):
                        if last_code[0] == "other":
                            refs_other.append({"law": last_code[1], "article_no": no})
                            last_end = m.end()
                            continue
                        target = last_code[1]
                    else:
                        target = BARE_REF_TARGET.get(aid, code)
                tid = f"{target}-{no}"
                (refs_int if target == code else refs_ext).append(tid)
                last_code, last_end = ("law", target), m.end()

            rec = {
                "id": aid,
                "law_code": code,
                "law_name": name,
                "law_level": meta.get("位階") or ("主管機關令" if is_notice else ("行政規則" if is_rule else "命令")),
                "amended_date": meta.get("修正日期"),
                "chapter_no": a["chapter_no"],
                "chapter_title": a["chapter_title"],
                "section_no": a["section_no"],
                "section_title": a["section_title"],
                "article_no": a["article_no"],
                "article_label": a["article_label"],
                "breadcrumb": breadcrumb,
                "text": text,
                "chars": len(text.replace("\n", "")),
                "n_paragraphs": sum(1 for l in a["lines"] if not RE_KUAN.match(l) and not RE_MU.match(l)),
                "n_items": sum(1 for l in a["lines"] if RE_KUAN.match(l)),
                "n_subitems": sum(1 for l in a["lines"] if RE_MU.match(l)),
                "has_anaphora": bool(RE_ANAPHORA.search(text)),
                "refs_external": sorted(set(refs_ext)),
                "refs_internal": sorted(set(refs_int)),
                "refs_other_law": refs_other,
                "ref_notes": [],
                "refs_unresolved": unresolved,
                "is_deleted": text.strip() in ("（刪除）", "(刪除)"),
                "source_url": meta.get("來源", "").split(" ")[-1] if (is_notice or is_rule)
                else f"https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode={code}",
                "license": LICENSE,
                "compile_cutoff": meta.get("整編截止日"),
                "corpus_version": CORPUS_VERSION,
                "text_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
            }
            if meta.get("收錄範圍"):                                # 只收部分條文的法規（例如資通安全管理法），資料範圍要寫清楚
                rec["law_partial"] = meta["收錄範圍"]
            (excluded if rec["is_deleted"] else active).append(rec)

    # v1 條文原樣保留，只更新版本與反向引用
    records = []
    for r in v1:
        r = dict(r)
        r["corpus_version"] = CORPUS_VERSION
        records.append(r)
    records += active

    ids = {r["id"] for r in records}
    back = {}
    for r in records:
        for t in r["refs_external"]:
            back.setdefault(t, []).append(r["id"])
    for r in records:
        r["referenced_by"] = sorted(set(back.get(r["id"], [])))

    def dump(recs, fname):
        with open(os.path.join(DATA, fname), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(records, f"corpus_{CORPUS_VERSION}.jsonl")
    dump(excluded, f"corpus_{CORPUS_VERSION}_excluded.jsonl")

    # ---- 報表
    tz = timezone(timedelta(hours=8))
    lines = [f"# 語料 {CORPUS_VERSION} 建構報告", "",
             f"建構時間：{datetime.now(tz).strftime('%Y-%m-%d %H:%M')}（UTC+8）", "",
             "## 收錄法規", "",
             "| 代碼 | 法規 | 修正日期 | 有效條數 | 剔除（刪除） |", "|---|---|---|---|---|"]
    count = {}
    for r in records:
        count[r["law_code"]] = count.get(r["law_code"], 0) + 1
    excl = {}
    for r in excluded:
        excl[r["law_code"]] = excl.get(r["law_code"], 0) + 1
    seen = []
    for r in records:
        if r["law_code"] not in seen:
            seen.append(r["law_code"])
            lines.append(f"| `{r['law_code']}` | {r['law_name']} | {r['amended_date']} | "
                         f"{count[r['law_code']]} | {excl.get(r['law_code'], 0)} |")
    cs = [r["chars"] for r in records]
    lines += ["", f"合計 {len(records)} 條有效、{len(excluded)} 條剔除。", "",
              "## 長度（字元）", "",
              f"- 最短 {min(cs)}、中位數 {int(statistics.median(cs))}、最長 {max(cs)}", "",
              "## 交叉引用", ""]
    dangling = sorted({t for r in records for t in r["refs_external"] + r["refs_internal"] if t not in ids})
    cross = [(r["id"], t) for r in active for t in r["refs_external"]]
    lines += [f"- 新增法規引用其他法規條文：{len(cross)} 次",
              f"- 指向語料外的條號（多為已刪除或範圍外）：{len(dangling)} 個 {' '.join(dangling)}",
              f"- 引用語料外其他法律：{sum(len(r['refs_other_law']) for r in active)} 次"
              f"（{'、'.join(sorted({o['law'] for r in active for o in r['refs_other_law']}))}）", "",
              "## 來源", "",
              "- 子法：法務部全國法規資料庫「所有條文」頁面，逐部比對頁面文字的 SHA-1 後存成 data/raw/*.txt",
              "- v4 新增的三部（A0030064、A0030093、A0030095）取自 mojLawSplitJSON 鏡像（全國法規資料庫開放資料），"
              "轉檔前先拿鏡像和既有 11 部已複核子法逐條比對，220 條完全相同；之後再以內建瀏覽器擷取官方頁面逐條比對 SHA-1，45 條完全相符",
              "- v5 新增採購契約要項（行政規則，以「點」編號）：工程會網站所附 ODT 檔，解析段落後轉檔，全文 SHA-1 與瀏覽器端計算結果相符",
              "- v6 新增的三部（A0030065、A0030066、A0030105）取自 mojLawSplitJSON 鏡像（資料日 115 年 11 月 20 日）；"
              "已對照官方頁面確認修正日期、條數與章名；2026-12-16 以內建瀏覽器擷取官方頁面逐條比對 SHA-1，55 條完全相符",
              "- v7 新增的兩部（A0030314 涉及國家安全採購之廠商資格限制、A0030072 外國廠商參與非條約協定採購）"
              "取自 mojLawSplitJSON 鏡像；2026-12-16 以內建瀏覽器擷取官方頁面逐條比對 SHA-1，15 條完全相符（官方整編截止日 115 年 12 月 04 日）",
              "- v8 新增資通安全管理法第 10、11 條（A0030297，不屬採購法規，只收委外監督與危害國家資通安全產品兩條）："
              "取自 mojLawSplitJSON 鏡像；2026-12-22 第 10 條對照官方頁面 SHA-1 相符，第 11 條官方頁面當時打不開，"
              "改和臺北市法規查詢系統全文比對（除標點全形半形外相符），待官方頁面複核",
              "- 金額令：行政院公報第 28 卷第 245 期",
              "- 政府採購法、施行細則：沿用 v1（修正日期未變）", ""]
    with open(os.path.join(DATA, f"build_report_{CORPUS_VERSION}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"active={len(records)} excluded={len(excluded)} dangling={dangling}")


if __name__ == "__main__":
    main()
