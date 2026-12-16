"""Локальный HTML-отчёт по сохранённому прогону RC-3D."""

import csv
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import median

OUT = Path("artifacts/rc3d")
REASON = {
    "ok": "Принято",
    "matches": "Мало пар точек",
    "matrix": "Нет матрицы",
    "inliers": "Мало согласованных точек",
    "spread": "Точки на малой площади",
    "warp_check": "Геометрия, перекрытие или сходство",
    "ecc_failure": "ECC не сошёлся",
    "ecc_score": "Низкая корреляция ECC",
}


def improved(row):
    return bool(row["after"]) and float(row["after"]) < float(row["before"])


def build():
    groups = defaultdict(list)
    with (OUT / "metrics.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            groups[row["method"] + "-" + row["mode"]].append(row)
    expected = {r["pair"] for r in groups["ECC-ecc"]}
    if (
        len(groups) != 17
        or len(expected) != 100
        or any(
            len(rows) != 100 or {r["pair"] for r in rows} != expected
            for rows in groups.values()
        )
    ):
        raise ValueError(
            "Ожидается полный прогон 17 вариантов на одних и тех же 100 парах"
        )
    fallback = {r["pair"] for r in groups["ECC-ecc"] if r["reason"] == "ok"}
    summary, details = [], []
    for label, rows in groups.items():
        good = [r for r in rows if r["reason"] == "ok"]
        added = fallback - {r["pair"] for r in good}
        ms = median(float(r["ms"]) for r in rows)
        summary.append(
            f'<tr><td><a href="#{label}">{label}</a></td><td>{len(good)} / {len(rows)}</td>'
            f"<td>{sum(map(improved, good))}</td><td>+{len(added)}</td><td>{ms:.1f}</td></tr>"
        )
        details.append(
            f'<details id="{label}"><summary>{label} · принято {len(good)} из {len(rows)}</summary>'
        )
        reasons = Counter(r["reason"] for r in rows if r["reason"] != "ok")
        details.append(
            "<p>"
            + " · ".join(
                f"{REASON[reason]} — {n}" for reason, n in reasons.most_common()
            )
            + "</p>"
        )
        for r in rows:
            pair = r["pair"]
            status = (
                "reject"
                if r["reason"] != "ok"
                else ("better" if improved(r) else "worse")
            )
            text = REASON[r["reason"]]
            if r["after"]:
                text += f" · MAE {r['before']} → {r['after']}"
            if label != "ECC-ecc":
                text += f" · согласовано {r['inliers']} из {r['matches']}"
            overlay = f"{pair}-{label}.jpg"
            image = (
                f'<img loading="lazy" src="{overlay}" alt="Наложение">'
                if (r["mode"] == "magsac" or r["reason"] == "ok")
                and r["reason"] not in ("matrix", "matches")
                and (OUT / overlay).exists()
                else ""
            )
            details.append(
                f'<article class="{status}"><b>{pair} · {escape(r["reference"])} · {text}</b>'
                f'<div><img loading="lazy" src="{pair}.jpg" alt="Кадры A и B">{image}</div></article>'
            )
        details.append("</details>")
    page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Framekeep · RC-3D</title>
<style>
body{background:#121920;color:#e3edf6;font:16px/1.5 system-ui;max-width:1180px;margin:auto;padding:20px}
a,.better{color:#7ee1bf}.reject{color:#ffc480}.worse{color:#ff9797}
table{width:100%;border-collapse:collapse;text-align:right}td,th{padding:7px;border-bottom:1px solid #33414c}
td:first-child,th:first-child{text-align:left}section{overflow:auto}summary,select{cursor:pointer;padding:12px}
summary{background:#22303d;margin:6px 0}article{padding:12px 0}div{display:flex}img{width:33.33%}
img:first-child{width:66.66%}header{position:sticky;top:0;background:#121920;padding:10px 0}
@media(max-width:680px){div{display:block}img,img:first-child{width:100%}}
</style><h1 id="start">Framekeep · RC-3D</h1>
<p>Средняя абсолютная разница яркости (MAE) измерена вне размеченных объектов на общей
области до и после коррекции. Меньшая разница не гарантирует точного совмещения.
Время — медиана обработки пары на CPU без чтения файлов и сохранения превью.</p>
<section><table><tr><th>Метод</th><th>Принято</th><th>MAE снизилась</th><th>Добавит ECC</th><th>мс</th></tr>
__TABLE__</table></section>
<p>Слева направо — A, B и наложение после преобразования (если сохранено).
У отклонённых гипотез MAGSAC++ наложение показывает причину возможной ошибки.</p>
<header><a href="#start">↑ Сводка</a> · <a href="metrics.csv">CSV</a> ·
<select aria-label="Фильтр"><option value="">Все пары</option><option value="reject">Отказы</option>
<option value="better">MAE снизилась</option><option value="worse">MAE не снизилась</option></select></header>
__DETAILS__
<script>
document.querySelector("select").onchange=function(){
 for(const a of document.querySelectorAll("article"))a.hidden=!!this.value&&!a.classList.contains(this.value)
};
for(const a of document.querySelectorAll("td a"))a.onclick=()=>{
 const d=document.getElementById(a.hash.slice(1));d.open=true
};
</script></html>"""
    (OUT / "index.html").write_text(
        page.replace("__TABLE__", "".join(summary)).replace(
            "__DETAILS__", "".join(details)
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    build()
