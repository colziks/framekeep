import type { Comparison, Finding } from "../entities/comparison";
import type { Frame, Scene } from "../entities/scene";
import type {
  ComparisonIn,
  ComparisonReport,
  ReviewIn,
  SceneIn,
} from "./types";

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch("/api" + path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    if (response.status === 501)
      throw new Error(
        "Сервер пока не поддерживает эту операцию. Попробуйте демо.",
      );
    throw new Error(
      data?.detail?.message ||
        data?.detail?.[0]?.msg ||
        "Сервер не вернул данные (HTTP " + response.status + ").",
    );
  }
  return data;
}
function json(body: unknown, method = "POST") {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}
export const api = {
  scenes: () => request<Scene[]>("/scenes"),
  create: (scene: SceneIn) => request<Scene>("/scenes", json(scene)),
  upload: (scene: string, file: File) => {
    const body = new FormData();
    body.append("file", file);
    return request<Frame>("/scenes/" + scene + "/takes", {
      method: "POST",
      body,
    });
  },
  compare: (pair: ComparisonIn) =>
    request<Comparison>("/comparisons", json(pair)),
  status: (id: string, signal: AbortSignal) =>
    request<Comparison>("/comparisons/" + id, { signal }),
  review: (id: string, input: ReviewIn) =>
    request<Finding>("/findings/" + id + "/review", json(input, "PATCH")),
  report: (id: string) =>
    request<ComparisonReport>("/comparisons/" + id + "/report"),
};
export function message(error: unknown) {
  return error instanceof TypeError
    ? "Нет связи с сервером. Проверьте подключение."
    : error instanceof Error
      ? error.message
      : "Ошибка запроса";
}
