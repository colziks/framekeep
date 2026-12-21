import type { ArtifactKind, Comparison } from "../entities/comparison";
import type { ComparisonReport } from "./types";

// Детерминированная тестовая пара с двумя изменениями в рабочих координатах.
function still(kind: ArtifactKind) {
  const canvas = document.createElement("canvas");
  canvas.width = 960;
  canvas.height = 540;
  const c = canvas.getContext("2d")!;
  const sky = c.createLinearGradient(0, 0, 0, 540);
  sky.addColorStop(0, "#544a85");
  sky.addColorStop(0.64, "#ffb780");
  sky.addColorStop(1, "#e96d56");
  c.fillStyle = kind === "difference" ? "#100f19" : sky;
  c.fillRect(0, 0, 960, 540);
  function sun(x: number) {
    c.fillStyle = "#ffedb9";
    c.beginPath();
    c.arc(x, 155, 68, 0, Math.PI * 2);
    c.fill();
  }
  if (kind !== "difference") {
    for (let i = 0; i < 80; i++)
      c.fillRect((i * 167) % 960, (i * i * 73) % 190, 1.8, 1.8);
    sun(kind === "reference" ? 620 : 730);
    for (const [i, color] of ["#ad5865", "#733f60", "#342945"].entries()) {
      c.fillStyle = color;
      c.beginPath();
      c.moveTo(0, 540);
      for (let x = 0; x <= 960; x += 4)
        c.lineTo(
          x,
          276 + i * 48 + 39 * Math.sin(x / 99 + i) + 12 * Math.cos(x / 44),
        );
      c.lineTo(960, 540);
      c.fill();
    }
    c.fillStyle = "#272540";
    c.fillRect(0, 420, 960, 120);
    for (let i = 0; i < 24; i++) {
      c.fillStyle = "#ffd99255";
      c.fillRect((i * 137) % 960, 426 + i * 5, 64, 2);
    }
  } else {
    sun(620);
    sun(730);
  }
  if (kind !== "candidate") {
    c.fillStyle = kind === "reference" ? "#221931" : "#ffedb9";
    c.fillRect(205, 239, 14, 174);
    for (let i = 0; i < 3; i++) {
      c.beginPath();
      c.moveTo(212, 197 + i * 44);
      c.lineTo(143 - i * 8, 311 + i * 41);
      c.lineTo(281 + i * 8, 311 + i * 41);
      c.fill();
    }
  }
  return canvas.toDataURL();
}
export function example(): Comparison {
  return {
    comparison_id: "demo",
    reference_frame_id: "A",
    candidate_frame_id: "B",
    status: "done",
    algo_version: "Демо",
    alignment: null,
    error: null,
    coordinate_space: { width: 960, height: 540, scale_to_original: 1 },
    artifacts: {
      reference: still("reference"),
      candidate: still("candidate"),
      difference: still("difference"),
    },
    findings: [
      {
        id: "sun",
        type: "moved",
        bbox_xywh: [550, 85, 250, 140],
        score: 0.97,
        source: "ssim",
        review_status: "pending",
        comment: null,
      },
      {
        id: "tree",
        type: "missing",
        bbox_xywh: [125, 195, 174, 220],
        score: 0.89,
        source: "absdiff",
        review_status: "pending",
        comment: null,
      },
    ],
  };
}
export function demoReport(job: Comparison): ComparisonReport {
  const summary = { accepted: 0, rejected: 0, pending: 0 };
  for (const f of job.findings) summary[f.review_status]++;
  return { generated_at: new Date().toISOString(), summary, comparison: job };
}
