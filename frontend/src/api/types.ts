// HTTP DTO. Источник контракта — backend/backend.yaml.

import type { Comparison, ReviewStatus } from "../entities/comparison";
import type { FrameId } from "../entities/scene";

export interface SceneIn {
  title: string;
  description?: string;
}

export interface UploadTakeForm {
  file: File;
  timecode_ms?: number;
}

export interface ComparisonIn {
  reference_frame_id: FrameId;
  candidate_frame_id: FrameId;
}

export interface ReviewIn {
  status: ReviewStatus;
  comment?: string | null;
}

export interface ComparisonReport {
  generated_at: string;
  comparison: Comparison;
  summary: Record<ReviewStatus, number>;
}

export interface Health {
  status: "ok";
  model_mode: "classical" | "detector";
}

export interface ErrorResponse {
  detail: { code: string; message: string };
}
