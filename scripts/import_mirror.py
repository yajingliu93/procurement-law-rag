#!/usr/bin/env python3
"""把 mojLawSplitJSON 鏡像（全國法規資料庫開放資料的逐條 JSON）轉成 data/raw/<代碼>.txt

用法：
  python3 -I scripts/import_mirror.py <鏡像 JSON 路徑> [<整編截止日>]        轉檔，寫到 data/raw/
  python3 -I scripts/import_mirror.py --check <鏡像 JSON 路徑>               和既有 raw 檔逐條比對，不寫檔

鏡像來源：https://github.com/kong0107/mojLawSplitJSON（arranged 分支 ch/<代碼>.json）
鏡像不是官方網站，轉出的檔案標記「待官方頁面 SHA-1 複核」，複核後再改標頭。
鏡像沒有章節資訊；有分章的法規要對照官方頁面補「## 第 X 章」。
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")


def roc_date(yyyymmdd):
    y, m, d = int(yyyymmdd[:4]) - 1911, yyyymmdd[4:6], yyyymmdd[6:8]
    return f"民國 {y} 年 {m} 月 {d} 日"


def article_label(number):
    main, sub = divmod(int(number), 100)
    return f"第 {main} 條" + ("" if sub == 0 else f"之 {sub}"), (f"{main}" if sub == 0 else f"{main}-{sub}")


def flatten(nodes):
    out = []
    for n in nodes:
        out.append(n["text"].strip())
        out += flatten(n.get("children", []))
    return out


def articles_of(d):
    """[(條號, 條文各行)]，條號如 "4" 或 "4-1"（和 build_corpus 的 article_no 一致）"""
    res = []
    for a in d["articles"]:
        if "number" not in a:
            continue
        _, no = article_label(a["number"])
        res.append((no, flatten(a["content"])))
    return res


def read_raw(path):
    arts, cur = {}, None
    for line in open(path, encoding="utf-8").read().split("\n"):
        if line.startswith("@ "):
            no = line[2:].strip().replace("第", "").replace("條", "").replace(" ", "")
            cur = arts.setdefault(no, [])
        elif line.startswith("#"):
            cur = None if line.startswith("## ") else cur
        elif line.strip() and cur is not None:
            cur.append(line.strip())
    return arts


def sha(lines):
    return hashlib.sha1("\n".join(lines).encode("utf-8")).hexdigest()


def main():
    args = sys.argv[1:]
    check = args and args[0] == "--check"
    if check:
        args = args[1:]
    d = json.load(open(args[0], encoding="utf-8"))
    code = d["pcode"]
    mirror = articles_of(d)
    if check:
        mine = read_raw(os.path.join(RAW, f"{code}.txt"))
        diff = [no for no, lines in mirror if sha(lines) != sha(mine.get(no, []))]
        extra = sorted(set(mine) - {no for no, _ in mirror})
        print(f"{code} {d['name']}：鏡像 {len(mirror)} 條、既有 {len(mine)} 條；"
              f"內容不同 {len(diff)} 條 {diff}；既有多出 {extra}")
        return
    cutoff = args[1] if len(args) > 1 else ""
    lines = [f"# pcode={code}", f"# 法規名稱={d['name']}", f"# 修正日期={roc_date(d['LawModifiedDate'])}",
             "# 法規類別=" + " ＞ ".join(d.get("category", [])),
             f"# 整編截止日={cutoff}",
             "# 取得方式=mojLawSplitJSON 鏡像（全國法規資料庫開放資料）轉檔；待官方頁面 SHA-1 複核"]
    for no, body in mirror:
        lines.append(f"@ 第 {no} 條")
        lines += body
    out = os.path.join(RAW, f"{code}.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"寫入 {out}：{len(mirror)} 條")


if __name__ == "__main__":
    main()
