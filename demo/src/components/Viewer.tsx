// The image stage with the detector overlays, built on @vitavision/stage2d.
//
// Detector coordinates are pixel-centre (pixel i covers [i-0.5, i+0.5]), which
// is also stage2d's convention, so items are passed through unshifted.

import { useMemo, useState } from "react";
import {
  HeatmapLayer,
  ImageLayer,
  ImageStage,
  PointSet,
  StageReadout,
  StageToolbar,
  type PointSetItem,
  type StageView,
} from "@vitavision/stage2d";
import { AXIS_MARKER, axisItems, heatmapRgba, OVERLAY_COLORS, rampCss, WEDGE_MARKER } from "./overlays";
import type { DetectedCorner, HeatmapData } from "../types/chess-corners";

export type LayerId = "heatmap" | "corners" | "axes" | "wedges";

export interface ViewerImage {
  url: string;
  name: string;
  width: number;
  height: number;
}

interface ViewerProps {
  image: ViewerImage | null;
  corners: readonly DetectedCorner[];
  heatmap: HeatmapData | null;
  visible: Record<LayerId, boolean>;
}

const MARKERS = { axis: AXIS_MARKER, wedge: WEDGE_MARKER };
const DEG = 180 / Math.PI;

export function Viewer({ image, corners, heatmap, visible }: ViewerProps) {
  const [view, setView] = useState<StageView | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);

  const cornerItems = useMemo<PointSetItem[]>(() => {
    const maxResponse = Math.max(0, ...corners.map((c) => Math.abs(c.response)));
    return corners.map((c, i) => {
      const t = maxResponse > 0 ? Math.abs(c.response) / maxResponse : 0;
      return { id: i, x: c.x, y: c.y, kind: "dot", color: rampCss(t) };
    });
  }, [corners]);

  const axes = useMemo(() => axisItems(corners, false), [corners]);
  const wedges = useMemo(() => axisItems(corners, true), [corners]);
  const heatmapPixels = useMemo(() => (heatmap ? heatmapRgba(heatmap) : null), [heatmap]);

  const hoveredCorner = hovered === null ? undefined : corners[hovered];

  if (!image) return <div className="grid h-full place-items-center text-sm text-fg-muted">Choose a sample or upload an image.</div>;

  return (
    <ImageStage
      className="h-full"
      image={image}
      view={view}
      onView={setView}
      initialView="fit"
      toolbar={<StageToolbar />}
      readout={<StageReadout cursor={cursor} />}
      onHover={setCursor}
      banner={
        hoveredCorner && (
          <dl className="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 rounded-panel border border-line bg-overlay/90 px-3 py-2 font-mono text-xs text-fg tabular-nums backdrop-blur">
            <dt className="text-fg-muted">x, y</dt>
            <dd>
              {hoveredCorner.x.toFixed(2)}, {hoveredCorner.y.toFixed(2)}
            </dd>
            <dt className="text-fg-muted">response</dt>
            <dd>{hoveredCorner.response.toFixed(1)}</dd>
            <dt style={{ color: OVERLAY_COLORS.axis0 }}>axis 0</dt>
            <dd>
              {(hoveredCorner.axes[0].angle * DEG).toFixed(1)}° (fit SE {(hoveredCorner.axes[0].fitStdError * DEG).toFixed(1)}°)
            </dd>
            <dt style={{ color: OVERLAY_COLORS.axis1 }}>axis 1</dt>
            <dd>
              {(hoveredCorner.axes[1].angle * DEG).toFixed(1)}° (fit SE {(hoveredCorner.axes[1].fitStdError * DEG).toFixed(1)}°)
            </dd>
          </dl>
        )
      }
    >
      <ImageLayer src={image.url} alt={image.name} />
      {visible.heatmap && heatmap && heatmapPixels && (
        <HeatmapLayer rgba={heatmapPixels} width={heatmap.width} height={heatmap.height} alt="Dense detector response" />
      )}
      {visible.wedges && <PointSet items={wedges} markers={MARKERS} pickable={false} halo={false} label="Axis fit-error wedges" />}
      {visible.axes && <PointSet items={axes} markers={MARKERS} pickable={false} label="Orientation axes" />}
      {visible.corners && (
        <PointSet
          items={cornerItems}
          hoveredId={hovered}
          onHoverChange={(id) => setHovered(typeof id === "number" ? id : null)}
          label="Detected corners"
        />
      )}
    </ImageStage>
  );
}
