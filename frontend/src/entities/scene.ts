export type FrameId = string;
export type SceneId = string;

export interface Scene {
  id: SceneId;
  title: string;
  description: string;
}

export interface Frame {
  id: FrameId;
  take_id: string;
  width: number;
  height: number;
  timecode_ms: number | null;
}
