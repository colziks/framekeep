import { useEffect, useState } from "react";

export function UploadArea({
  letter,
  file,
  choose,
}: {
  letter: "A" | "B";
  file?: File;
  choose: (file?: File) => void;
}) {
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    if (!file) {
      setUrl("");
      return;
    }
    const link = URL.createObjectURL(file);
    setUrl(link);
    return () => URL.revokeObjectURL(link);
  }, [file]);
  function select(next?: File) {
    if (!next) return;
    const reason = !["image/png", "image/jpeg", "image/webp"].includes(
      next.type,
    )
      ? "Нужен PNG, JPEG или WebP"
      : next.size > 30 * 1024 * 1024
        ? "Размер файла превышает 30 МиБ"
        : "";
    setError(reason);
    choose(reason ? undefined : next);
  }
  return (
    <div className="slot">
      <div className="row">
        <strong>
          <b>{letter}</b>
          {letter === "A" ? "Эталон" : "Новый дубль"}
        </strong>
        {file && (
          <button type="button" className="link" onClick={() => choose()}>
            Убрать
          </button>
        )}
      </div>
      <label
        className="drop"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          if (!e.currentTarget.querySelector("input:disabled"))
            select(e.dataTransfer.files[0]);
        }}
      >
        <input
          aria-label={"Кадр " + letter}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          onChange={(e) => {
            select(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        {file && url ? (
          <img
            alt={file.name}
            src={url}
            onError={() => {
              choose();
              setError("Не удалось открыть изображение");
            }}
          />
        ) : (
          <>
            <svg
              width="48"
              height="48"
              viewBox="0 0 48 48"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <rect x="4" y="9" width="36" height="29" rx="5" />
              <circle cx="15" cy="18" r="3" />
              <path d="M5 33l9-8 6 5 9-11 5 6" />
              <circle cx="37" cy="35" r="10" fill="#22252b" />
              <path d="M33 35h8m-4-4v8" />
            </svg>
            <strong>Выберите кадр {letter}</strong>
            <small>или перетащите файл сюда</small>
          </>
        )}
      </label>
      {file && <small className="filename">{file.name}</small>}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
