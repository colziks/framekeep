import { useState } from "react";
import type { Finding, ReviewStatus } from "../entities/comparison";
import type { ReviewIn } from "../api/types";
const names = {
  visual_change: "Изменение",
  moved: "Смещение",
  missing: "Объект исчез",
  color: "Изменение цвета",
  liquid_level: "Уровень жидкости",
};
const statuses = {
  pending: "На проверке",
  accepted: "Подтверждено",
  rejected: "Отклонено",
};

type Props = {
  items: Finding[];
  selected: number;
  select: (i: number) => void;
  busy: boolean;
  save: (id: string, data: ReviewIn) => Promise<boolean>;
};
export function FindingsPanel({ items, selected, select, busy, save }: Props) {
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const current = items[selected];
  if (!current) return <aside>Различий не найдено</aside>;
  const comment = drafts[current.id] ?? current.comment ?? "";
  async function submit(status: ReviewStatus) {
    if (await save(current.id, { status, comment: comment.trim() || null })) {
      setDrafts((previous) => {
        const next = { ...previous };
        delete next[current.id];
        return next;
      });
    }
  }
  return (
    <aside>
      <div className="row">
        <strong>Замечания</strong>
        <small>
          Проверено {items.filter((f) => f.review_status !== "pending").length}{" "}
          / {items.length}
        </small>
      </div>
      <div className="list">
        {items.map((f, i) => (
          <button
            key={f.id}
            aria-pressed={i === selected}
            onClick={() => select(i)}
          >
            <b>{i + 1}</b>
            <span>
              {names[f.type]}
              <small className={f.review_status}>
                {statuses[f.review_status]}
                {drafts[f.id] !== undefined ? " · черновик" : ""}
              </small>
            </span>
            <small>{Math.round(f.score * 100)}%</small>
          </button>
        ))}
      </div>
      <fieldset disabled={busy}>
        <label>
          Комментарий
          <textarea
            maxLength={2000}
            placeholder="Что изменилось в кадре?"
            value={comment}
            onChange={(e) =>
              setDrafts({ ...drafts, [current.id]: e.target.value })
            }
          />
        </label>
        <div className="actions">
          <button className="primary" onClick={() => submit("accepted")}>
            Подтвердить
          </button>
          <button onClick={() => submit("rejected")}>Отклонить</button>
        </div>
        <button
          className="link"
          disabled={comment === (current.comment ?? "")}
          onClick={() => submit(current.review_status)}
        >
          Сохранить комментарий
        </button>
      </fieldset>
      {Object.keys(drafts).length > 0 && (
        <small>В отчёт попадут только сохранённые данные.</small>
      )}
    </aside>
  );
}
