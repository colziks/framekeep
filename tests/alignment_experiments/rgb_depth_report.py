"""Сравнение способов совмещения по тем же контрольным точкам RC-3D."""

import csv
from statistics import median

import numpy as np
from rc3d_bench import OUT, pairs
from registration_local import depth_map
from registration_report import passed
from rgb_depth import ROOT


def load(path, method):
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == method]
    if len(rows) != 100 or len({r["pair"] for r in rows}) != 100:
        raise ValueError(f"Неполный прогон {path} / {method}")
    return {r["pair"]: r for r in rows}


def depth_errors():
    # Сравниваем с показаниями сенсора только после обоих прогонов.
    with (ROOT / "sensor.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "size", "mae_m", "abs_rel", "median_ratio"])
        for key, (_, _, name), _ in pairs():
            truth = depth_map(name)
            valid = truth > 0
            for size in ("294", "518"):
                z = np.load(ROOT / size / f"{key}.npy").astype(np.float32)
                diff = np.abs(z[valid] - truth[valid])
                writer.writerow(
                    [
                        key,
                        size,
                        diff.mean(),
                        (diff / truth[valid]).mean(),
                        np.median(z[valid] / truth[valid]),
                    ]
                )


def report():
    small = ROOT / "294/metrics.csv"
    large = ROOT / "518/metrics.csv"
    runs = {
        "Без глубины · сетка": load(large, "mesh"),
        "294 · PnP + DIS": load(small, "single"),
        "294 · комбинация": load(small, "combined"),
        "518 · только PnP": load(large, "projection"),
        "518 · PnP + DIS": load(large, "single"),
        "518 · комбинация": load(large, "combined"),
        "LiDAR · комбинация": load(OUT / "guard.csv", "guard"),
    }
    ref = runs["LiDAR · комбинация"]
    keys = [k for k in ref if int(ref[k]["controls"]) >= 8]
    summary = []
    for label, rows in runs.items():
        if {k: r["controls"] for k, r in rows.items()} != {
            k: r["controls"] for k, r in ref.items()
        }:
            raise ValueError(label)
        ok = sum(passed(rows[k]) for k in keys)
        error = median(float(rows[k]["error"]) for k in keys if rows[k]["error"])
        times = [float(r["ms"]) for r in rows.values() if r.get("ms")]
        ms = f"{median(times):.0f}" if times else "—"
        folds = [float(r["fold_pct"]) for r in rows.values() if r.get("fold_pct")]
        fold = f"{median(folds):.2f}%" if folds else "—"
        summary.append(
            f"<tr><td>{label}</td><td>{ok} / {len(keys)}</td><td>{error:.2f}</td><td>{ms}</td><td>{fold}</td></tr>"
        )
        print(label, ok, round(error, 3), ms)
    examples = []
    for k in ref:
        variants = []
        for size in ("294", "518"):
            r = runs[f"{size} · комбинация"][k]
            state = "skip" if k not in keys else "ok" if passed(r) else "fail"
            pic = f"{size}/{k}.jpg"
            preview = (
                f'<img loading="lazy" src="{pic}" alt="Пара {k}">'
                if (ROOT / pic).exists()
                else "Нет проекции"
            )
            variants.append(
                f'<section class="{state} s{size}"><b>{k} · {size}</b> · '
                f"{r['error'] or '—'} px · {r['ms']} мс · LiDAR {ref[k]['error'] or '—'} px"
                f"{preview}</section>"
            )
        examples.extend(variants)
    html = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Framekeep · Глубина по RGB</title><style>
body{background:#121c24;color:#e3edf6;font:16px/1.5 system-ui;max-width:1340px;margin:auto;padding:18px}
table{width:100%;text-align:right;border-collapse:collapse}td,th{padding:9px;border-bottom:1px solid #344655}
td:first-child,th:first-child{text-align:left}.ok,a{color:#70e1c0}.fail{color:#ffb985}
img{display:block;width:100%;margin:7px 0 24px}header{position:sticky;top:0;background:#121c24;padding:10px 0}
select{padding:7px}nav{display:grid;grid-template-columns:repeat(5,1fr);text-align:center;margin-top:8px}
</style><h1 id="top">Глубина по RGB · RC-3D</h1>
<p>Первые и третьи кадры 100 троек. Критерий — не более 3 px медианной ошибки по точкам SIFT
при покрытии от 55%. Одна пара не набрала восьми точек. Оценка геометрии не гарантирует сохранность предметов.</p>
<table><tr><th>Вариант</th><th>Прошли</th><th>Медиана, px</th><th>CPU, мс</th><th>Складки</th></tr>ROWS</table>
<p>Складки — медианная доля локальных участков, где преобразование меняет ориентацию
или схлопывает координаты. Измерена во втором прогоне. Прочерк означает отсутствие замера.</p>
<p>Медиана времени построения карты включает XFeat, нужную оценку глубины и геометрию.
Медиана ошибок вычисляется по парам с картой и достаточным числом точек.
На карте глубины светлое ближе. Цвет нормирован для каждого кадра отдельно.</p>
<a href="294/metrics.csv">CSV 294</a> · <a href="518/metrics.csv">CSV 518</a> ·
<a href="sensor.csv">Сравнение с сенсором</a> · <a href="../rc3d/geometry.html">LiDAR</a>
<header><a href="#top">↑ Сводка</a>
<select id="size" aria-label="Размер"><option value="s294">294</option><option value="s518">518</option>
<option value="">Оба размера</option></select>
<select id="filter" aria-label="Результат"><option value="">Все пары</option><option value="ok">Прошли</option>
<option value="fail">Не прошли</option><option value="skip">Мало точек</option></select>
<nav><span>A</span><span>B</span><span>Глубина A</span><span>Результат</span><span>Наложение</span></nav></header>
EXAMPLES<script>
const filters=[...document.querySelectorAll("select")];
function update(){for(const el of document.querySelectorAll("section"))
el.hidden=filters.some(f=>f.value&&!el.classList.contains(f.value))}
filters.forEach(f=>f.onchange=update);update()
</script></html>"""
    (ROOT / "index.html").write_text(
        html.replace("ROWS", "".join(summary)).replace("EXAMPLES", "".join(examples)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    depth_errors()
    report()
