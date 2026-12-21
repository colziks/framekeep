import { useEffect, useState } from "react";
import { api, message } from "../api/client";
import { example, demoReport } from "../api/demo";
import type { ReviewIn } from "../api/types";
import type { Scene } from "../entities/scene";
import type { Comparison } from "../entities/comparison";
import { UploadArea } from "../components/UploadArea";
import { CompareCanvas } from "../components/CompareCanvas";
import { FindingsPanel } from "../components/FindingsPanel";
import "../style.css";

type Take = { file: File; id?: string };
export function ComparisonPage() {
  const [scenes, setScenes] = useState<Scene[]>([]);
  const [scene, setScene] = useState("");
  const [title, setTitle] = useState("");
  const [takes, setTakes] = useState<(Take | undefined)[]>([]);
  const [job, setJob] = useState<Comparison>();
  const [selected, select] = useState(0);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [offline, setOffline] = useState("");
  const [paused, pause] = useState(false);
  const demo = job?.comparison_id === "demo";
  const waiting = job?.status === "queued" || job?.status === "running";
  function refresh() {
    api
      .scenes()
      .then((data) => {
        setScenes(data);
        setOffline("");
      })
      .catch((e) => setOffline(message(e)));
  }
  useEffect(refresh, []);
  useEffect(() => {
    if (!job || !waiting || paused) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const result = await api.status(job.comparison_id, controller.signal);
        if (!controller.signal.aborted) setJob(result);
      } catch (e) {
        if (!controller.signal.aborted) {
          pause(true);
          setError(message(e));
        }
      }
    }, 1200);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [job, waiting, paused]);
  function start(next?: Comparison) {
    setError("");
    pause(false);
    select(0);
    setJob(next);
  }
  async function compare() {
    if (!takes[0] || !takes[1]) return;
    setError("");
    let id = scene;
    try {
      if (!id) {
        setBusy("Создаём сцену…");
        const created = await api.create({ title: title.trim() });
        id = created.id;
        setScenes((old) => [...old, created]);
        setScene(id);
        setTitle("");
      }
      // Сохраняем UUID удачных загрузок для повтора после частичной ошибки.
      const ids: string[] = [];
      for (const [index, take] of [takes[0], takes[1]].entries()) {
        setBusy("Загружаем кадр " + (index ? "B" : "A") + "…");
        const frame = take.id ?? (await api.upload(id, take.file)).id;
        setTakes((old) =>
          old.map((t, i) => (i === index ? { ...take, id: frame } : t)),
        );
        ids.push(frame);
      }
      setBusy("Запускаем сравнение…");
      start(
        await api.compare({
          reference_frame_id: ids[0],
          candidate_frame_id: ids[1],
        }),
      );
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy("");
    }
  }
  async function save(id: string, input: ReviewIn) {
    if (!job) return false;
    setBusy("Сохраняем…");
    setError("");
    try {
      const updated = demo
        ? {
            ...job.findings[selected],
            review_status: input.status,
            comment: input.comment ?? null,
          }
        : await api.review(id, input);
      setJob({
        ...job,
        findings: job.findings.map((f) => (f.id === id ? updated : f)),
      });
      return true;
    } catch (e) {
      setError(message(e));
      return false;
    } finally {
      setBusy("");
    }
  }
  async function download() {
    if (!job) return;
    setBusy("Готовим отчёт…");
    setError("");
    try {
      const report = demo
        ? demoReport(job)
        : await api.report(job.comparison_id);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(
        new Blob([JSON.stringify(report, null, 2)], {
          type: "application/json",
        }),
      );
      link.download = "framekeep-" + job.comparison_id + ".json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy("");
    }
  }
  return (
    <>
      <header>
        <div className="row wrap">
          <div className="brand">
            <i />
            Framekeep
          </div>
          {!job ? (
            <button disabled={!!busy} onClick={() => start(example())}>
              ▷　Открыть демо
            </button>
          ) : (
            <button disabled={!!busy} onClick={() => start()}>
              ←　К загрузке
            </button>
          )}
        </div>
      </header>
      <main className="wrap">
        <div className="row heading">
          <div>
            <small className="eyebrow">
              {demo
                ? "Демо · изменения сбросятся при выходе"
                : job
                  ? scenes.find((s) => s.id === scene)?.title
                  : "Контроль непрерывности"}
            </small>
            <h1>
              {!job
                ? "Сравнение кадров"
                : job.status === "done"
                  ? "Проверка различий"
                  : "Анализ кадров"}
            </h1>
          </div>
          {job?.status === "done" && (
            <button disabled={!!busy} onClick={download}>
              ↓　Скачать JSON
            </button>
          )}
        </div>
        {error && <p role="alert">{error}</p>}
        {busy && <p role="status">{busy}</p>}
        {!job && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              compare();
            }}
          >
            <fieldset disabled={!!busy}>
              <div className="scene">
                <label>
                  Сцена
                  <select
                    value={scene}
                    onChange={(e) => {
                      setScene(e.target.value);
                      setTakes(takes.map((t) => t && { file: t.file }));
                      setError("");
                    }}
                  >
                    <option value="">＋ Новая сцена</option>
                    {scenes.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.title}
                      </option>
                    ))}
                  </select>
                </label>
                {!scene && (
                  <label>
                    Название сцены
                    <input
                      required
                      maxLength={200}
                      value={title}
                      onChange={(e) => setTitle(e.target.value)}
                      placeholder="Например, 12 · Вечер в кафе"
                    />
                  </label>
                )}
              </div>
              {offline && (
                <div className="notice">
                  {offline}{" "}
                  <button type="button" className="link" onClick={refresh}>
                    Обновить список
                  </button>
                </div>
              )}
              <div className="pair">
                {(["A", "B"] as const).map((letter, i) => (
                  <UploadArea
                    key={letter}
                    letter={letter}
                    file={takes[i]?.file}
                    choose={(file) => {
                      const next = [...takes];
                      next[i] = file ? { file } : undefined;
                      setTakes(next);
                      setError("");
                    }}
                  />
                ))}
              </div>
              <div className="row bottom">
                <small>PNG, JPEG или WebP · до 30 МиБ на кадр</small>
                <button
                  className="primary"
                  disabled={!takes[0] || !takes[1] || (!scene && !title.trim())}
                >
                  Сравнить кадры　→
                </button>
              </div>
            </fieldset>
          </form>
        )}
        {waiting && (
          <section role="status">
            {paused ? (
              <button
                onClick={() => {
                  pause(false);
                  setError("");
                }}
              >
                Повторить запрос
              </button>
            ) : job.status === "queued" ? (
              "Сравнение в очереди…"
            ) : (
              "Ищем различия…"
            )}
          </section>
        )}
        {job?.status === "failed" && (
          <section role="alert">
            <h2>Анализ не удался</h2>
            {job.error?.message} {job.error?.code}
          </section>
        )}
        {job?.status === "needs_manual_alignment" && (
          <section>
            <h2>Требуется ручное выравнивание</h2>Совместите кадры в редакторе и
            загрузите их снова.
          </section>
        )}
        {job?.status === "done" && (
          <div className="review">
            <CompareCanvas job={job} selected={selected} select={select} />
            <FindingsPanel
              items={job.findings}
              selected={selected}
              select={select}
              busy={!!busy}
              save={save}
            />
          </div>
        )}
      </main>
    </>
  );
}
