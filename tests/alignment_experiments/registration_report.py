"""Отчёт о геометрической ошибке на RC-3D."""

import csv
from collections import defaultdict
from statistics import median

from rc3d_bench import OUT

LABELS = {
    "raw": "Исходный B",
    "orb": "ORB · гомография",
    "xfeat": "XFeat · гомография",
    "mesh": "Сетка",
    "mesh_dis": "Сетка + DIS",
    "depth": "Глубина + PnP",
    "depth_dis": "Глубина + DIS",
    "mesh_fine": "Сетка + точный DIS",
    "depth_fine": "Глубина + точный DIS",
    "corrected": "Локальная поправка глубины + DIS",
    "fusion": "Комбинация трёх карт",
    "guard": "Комбинация с защитой",
}


def passed(r):
    return r["error"] != "" and float(r["error"]) <= 3 and float(r["coverage"]) >= 0.55


def build():
    groups = defaultdict(list)
    for name in ("global", "local", "depth", "fine", "correct", "fusion", "guard"):
        with (OUT / f"{name}.csv").open() as stream:
            for row in csv.DictReader(stream):
                groups[row["method"]].append(row)
    summary = []
    for key, label in LABELS.items():
        if len({r["pair"] for r in groups[key]}) != 100:
            raise ValueError(f"Неполный прогон {key}")
        rows = [r for r in groups[key] if int(r["controls"]) >= 8]
        error = median(float(r["error"]) for r in rows if r["error"])
        total = sum(map(passed, rows))
        summary.append(
            f"<tr><td>{label}</td><td>{total} / {len(rows)}</td>"
            f'<td><meter max="{len(rows)}" value="{total}"></meter></td><td>{error:.2f}</td></tr>'
        )
    examples = []
    for row in groups["guard"]:
        pair = row["pair"]
        status = "pass" if passed(row) else "miss"
        if int(row["controls"]) < 8:
            status = "skip"
        image = f"guard-{pair}.jpg"
        if (OUT / image).exists():
            examples.append(
                f'<article class="{status}"><b>{pair} · точек {row["controls"]} · '
                f"ошибка {row['error'] or 'нет оценки'} px</b>"
                f'<img loading="lazy" src="{image}" alt="Пара {pair}"></article>'
            )
    page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Framekeep · Точность совмещения</title>
<style>
body{background:#111a22;color:#dfeaf1;font:16px/1.5 system-ui;max-width:1280px;margin:auto;padding:20px}
table{width:100%;text-align:right;border-collapse:collapse}td,th{padding:7px;border-bottom:1px solid #36444d}
meter{width:100%;height:20px}td:first-child,th:first-child{text-align:left}td:nth-child(3){width:30%}
img{display:block;width:100%;margin:8px 0 24px}a,.pass,tr:last-child{color:#78ebc8}.miss{color:#ffc371}
header{position:sticky;top:0;padding:12px 0;background:#111a22}select{padding:8px}
</style><h1 id="start">Framekeep · Точность совмещения</h1>
<p>Ориентир для пары — медианная ошибка до 3 px на 8 и более контрольных точках SIFT при
покрытии от 55%. Точки подобраны автоматически и могут содержать ошибки.
Столбец справа — медиана по оценённым парам с картой. Отсутствие карты считается неудачей.</p>
<table><tr><th>Вариант</th><th>Прошли</th><th></th><th>px</th></tr>__SUMMARY__</table>
<p>Для 3D-вариантов использована глубина RC-3D. Проверка на исследовательской выборке
не измеряет точность поиска отличий на новых дублях.</p>
<h2>Сохранность изменения</h2>
<p>Эталон, рабочая align(), точный поток поверх известной геометрии, поток с защитой.
В третьем фрагменте видно, как локальная деформация скрывает добавленный знак.</p>
<img src="control.png" style="max-width:768px" alt="Тест со знаком">
<header><a href="#start">↑ Сводка</a> · <a href="guard.csv">CSV</a> ·
<select aria-label="Результат"><option value="">Все пары</option><option value="pass">Прошли</option>
<option value="miss">Не прошли</option><option value="skip">Мало точек</option></select>
<br>A · B · результат с защитой · наложение с A</header>__EXAMPLES__
<script>document.querySelector('select').onchange=function(){
for(const a of document.querySelectorAll('article'))a.hidden=!!this.value&&!a.classList.contains(this.value)
}</script></html>"""
    (OUT / "geometry.html").write_text(
        page.replace("__SUMMARY__", "".join(summary)).replace(
            "__EXAMPLES__", "".join(examples)
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    build()
