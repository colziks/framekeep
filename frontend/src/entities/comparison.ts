import type { FrameId } from "./scene";

export type ComparisonId = string;
export type FindingId = string;
export type ComparisonStatus = "queued" | "running" | "done" | "needs_manual_alignment" | "failed";
export type ReviewStatus = "pending" | "accepted" | "rejected";
export type FindingType = "visual_change" | "moved" | "missing" | "color" | "liquid_level";
export type FindingSource = "ssim" | "absdiff" | "detector" | "color_hist";
export type ArtifactKind = "reference" | "candidate" | "difference";
export type BoundingBox = [x: number, y: number, width: number, height: number];

export interface Finding {
  id: FindingId;
  type: FindingType;
  bbox_xywh: BoundingBox;
  score: number;
  source: FindingSource;
  review_status: ReviewStatus;
  comment: string | null;
}

export interface CoordinateSpace {
  width: number;
  height: number;
  scale_to_original: number;
}

export interface Alignment {
  method: string;
  status: "ok" | "needs_manual_alignment";
  inliers: number;
  inlier_ratio: number;
  coverage: number;
}

export interface JobFailure {
  code: string;
  message: string;
}

export interface Comparison {
  comparison_id: ComparisonId;
  reference_frame_id: FrameId;
  candidate_frame_id: FrameId;
  algo_version: string | null;
  status: ComparisonStatus;
  alignment: Alignment | null;
  coordinate_space: CoordinateSpace | null;
  findings: Finding[];
  artifacts: Record<ArtifactKind, string> | null;
  error: JobFailure | null;
}
