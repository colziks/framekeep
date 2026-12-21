import { useState } from "react";
import type { Comparison, ArtifactKind } from "../entities/comparison";
const views = {
  reference: "A · Эталон",
  candidate: "B · Дубль",
  difference: "Разница",
};
export function CompareCanvas({
  job,
  selected,
  select,
}: {
  job: Comparison;
  selected: number;
  select: (i: number) => void;
}) {
  const [view, setView] = useState<ArtifactKind>("candidate");
  const [failed, setFailed] = useState(false);
  const space = job.coordinate_space;
  if (!space || !job.artifacts)
    return <p role="alert">Нет данных для просмотра</p>;
  return (
    <section>
      <div className="tabs">
        {(Object.keys(views) as ArtifactKind[]).map((key) => (
          <button
            key={key}
            aria-pressed={view === key}
            onClick={() => {
              setFailed(false);
              setView(key);
            }}
          >
            {views[key]}
          </button>
        ))}
      </div>
      {failed ? (
        <button onClick={() => setFailed(false)}>
          Повторить загрузку кадра
        </button>
      ) : (
        <div
          className="frame"
          style={{ aspectRatio: space.width + "/" + space.height }}
        >
          <img
            key={view}
            src={job.artifacts[view]}
            alt={views[view]}
            onError={() => setFailed(true)}
          />
          {job.findings.map(({ bbox_xywh: [x, y, w, h], id }, i) => (
            <button
              key={id}
              className="box"
              aria-label={"Область " + (i + 1)}
              aria-pressed={selected === i}
              onClick={() => select(i)}
              style={{
                left: (x / space.width) * 100 + "%",
                top: (y / space.height) * 100 + "%",
                width: (w / space.width) * 100 + "%",
                height: (h / space.height) * 100 + "%",
              }}
            >
              <span>{i + 1}</span>
            </button>
          ))}
        </div>
      )}
      <small>
        {space.width} × {space.height} px · {job.algo_version}
      </small>
    </section>
  );
}
