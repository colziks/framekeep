"""Run against Vite with Python Playwright and Chromium, without backend or ML."""

import base64
import json
import shutil
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright


def run(page):
    scene = {"id": str(uuid4()), "title": "Кафе", "description": ""}
    frames = []
    job = {"comparison_id": str(uuid4()), "status": "queued", "findings": []}
    outcome = "done"
    attempts = 0
    polls = 0
    reviews = 0
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )

    def handle(route):
        nonlocal attempts, polls, reviews
        req = route.request
        path = req.url.split("/api/")[1]
        if path == "scenes":
            if req.method == "GET":
                return route.fulfill(json=[dict(scene, id=str(uuid4()), title="Дом")])
            assert req.post_data_json["title"] == scene["title"]
            return route.fulfill(json=scene, status=201)
        if path.endswith("/takes"):
            assert path == f"scenes/{scene['id']}/takes"
            assert b'name="file"' in req.post_data_buffer
            attempts += 1
            if attempts == 2:
                return route.fulfill(
                    status=413, json={"detail": {"message": "Слишком большой файл"}}
                )
            frames.append(str(uuid4()))
            return route.fulfill(status=201, json={"id": frames[-1]})
        if path == "comparisons":
            assert frames == [
                req.post_data_json[k]
                for k in ("reference_frame_id", "candidate_frame_id")
            ]
            job.update(req.post_data_json, status="queued", findings=[], artifacts=None)
            polls = 0
            return route.fulfill(status=202, json=job)
        if path.endswith("/review"):
            assert req.method == "PATCH"
            reviews += 1
            if reviews == 1:
                return route.fulfill(
                    status=500, json={"detail": {"message": "Ошибка записи"}}
                )
            finding = job["findings"][0]
            finding.update(
                review_status=req.post_data_json["status"],
                comment=req.post_data_json["comment"],
            )
            return route.fulfill(json=finding)
        if path.endswith("/report"):
            return route.fulfill(json={"comparison": job, "summary": {"accepted": 1}})
        if "/artifacts/" in path:
            return route.fulfill(content_type="image/png", body=png)
        assert path == "comparisons/" + job["comparison_id"]
        polls += 1
        job["status"] = "running" if polls == 1 else outcome
        if job["status"] == "done":
            job.update(
                coordinate_space={"width": 960, "height": 540},
                artifacts={
                    k: f"/api/{path}/artifacts/{k}"
                    for k in ("reference", "candidate", "difference")
                },
                findings=[
                    {
                        "id": str(uuid4()),
                        "type": "moved",
                        "score": 0.95,
                        "bbox_xywh": [240, 54, 96, 108],
                        "review_status": "pending",
                        "comment": None,
                    }
                ],
            )
        elif job["status"] == "failed":
            job["error"] = {"code": "test", "message": "Сбой обработки"}
        route.fulfill(json=job)

    page.route("http://localhost:5173/api/**", handle)
    page.goto("http://localhost:5173/")
    page.locator("select").select_option(label="Дом")
    page.locator("select").select_option(value="")
    page.get_by_label("Название сцены").fill("Кафе")
    for letter in "AB":
        page.get_by_label("Кадр " + letter).set_input_files(
            {"name": letter + ".png", "mimeType": "image/png", "buffer": png}
        )

    def click(text):
        page.get_by_text(text, exact=False).first.click(timeout=5500)

    click("Сравнить кадры")
    expect(page.get_by_role("alert")).to_have_text("Слишком большой файл")
    click("Сравнить кадры")
    expect(page.locator(".box")).to_be_visible()
    for width in (1280, 360):
        page.set_viewport_size({"width": width, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        frame = page.locator(".frame").bounding_box()
        box = page.locator(".box").bounding_box()
        assert abs(box["x"] - frame["x"] - frame["width"] / 4) < 1
        assert abs(box["height"] - frame["height"] / 5) < 1
    click("Разница")
    page.locator("textarea").fill("Проверено")
    click("Подтвердить")
    expect(page.get_by_role("alert")).to_have_text("Ошибка записи")
    expect(page.locator("textarea")).to_have_value("Проверено")
    click("Подтвердить")
    expect(page.locator(".accepted")).to_be_visible()
    with page.expect_download() as download:
        click("Скачать JSON")
    report = json.loads(download.value.path().read_text())
    assert report["comparison"]["findings"][0]["comment"] == "Проверено"
    assert polls == 2
    for outcome, label in [
        ("failed", "Анализ не удался"),
        ("needs_manual_alignment", "Требуется ручное выравнивание"),
    ]:
        click("К загрузке")
        click("Сравнить кадры")
        expect(page.get_by_text(label)).to_be_visible()
    click("К загрузке")
    click("Открыть демо")
    page.get_by_label("Область 2").click()
    click("Отклонить")
    expect(page.locator(".rejected")).to_be_visible()
    assert reviews == 2


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=shutil.which("chromium"))
        run(browser.new_page())
        browser.close()
        print("Framekeep review OK")
