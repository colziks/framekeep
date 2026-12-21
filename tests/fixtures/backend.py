"""Запросы к публичному API для интеграционных тестов."""


def upload(client, scene, data, **fields):
    return client.post(
        f"/api/scenes/{scene['id']}/takes",
        files={"file": ("sample.png", data, "image/png")},
        data=fields,
    )


def compare(client, reference, candidate):
    return client.post(
        "/api/comparisons",
        json={"reference_frame_id": reference, "candidate_frame_id": candidate},
    )
