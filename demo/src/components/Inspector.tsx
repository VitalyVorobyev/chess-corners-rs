// Right-hand inspector: image source, detector settings and layers. Built
// from @vitavision/ui and @vitavision/workbench.

import { Badge, Button, Checkbox, DensityProvider, Field, InfoHint, Section, Select, Slider } from "@vitavision/ui";
import { FileDrop } from "@vitavision/workbench";
import { OVERLAY_COLORS } from "./overlays";
import type { LayerId } from "./Viewer";
import { defaultThreshold, type DetectResult } from "../lib/detector";
import type { DetectorSettings, OrientationKind, Preset } from "../types/chess-corners";

export const SAMPLES = [
  { label: "Small", url: "./samples/small.png" },
  { label: "Mid", url: "./samples/mid.png" },
  { label: "Large", url: "./samples/large.png" },
] as const;

interface InspectorProps {
  settings: DetectorSettings;
  onSettings: (patch: Partial<DetectorSettings>) => void;
  imageSize: { width: number; height: number } | null;
  onFile: (file: File) => void;
  onSample: (url: string) => void;
  loading: boolean;
  result: DetectResult | null;
  error: string | null;
  detecting: boolean;
  visible: Record<LayerId, boolean>;
  onVisible: (id: LayerId, on: boolean) => void;
}

export function Inspector(p: InspectorProps) {
  const s = p.settings;

  return (
    <DensityProvider value="compact">
      <div className="flex flex-col gap-5 p-3">
        <Section title="Image">
          <FileDrop accept="image/*" multiple={false} overlay buttonLabel="Upload image…" overlayMessage="Drop image to load" onFiles={(f) => f[0] && p.onFile(f[0])} />
          <div className="grid grid-cols-3 gap-1">
            {SAMPLES.map((x) => (
              <Button key={x.url} variant="secondary" size="sm" onClick={() => p.onSample(x.url)}>
                {x.label}
              </Button>
            ))}
          </div>
          <p className="font-mono text-xs text-fg-muted">
            {p.loading ? "Loading…" : p.imageSize ? `${p.imageSize.width} × ${p.imageSize.height} px` : "No image"}
          </p>
        </Section>

        <div className="flex flex-wrap gap-1.5" aria-live="polite">
          {p.error ? (
            <Badge tone="defect">{p.error}</Badge>
          ) : p.detecting ? (
            <Badge tone="info">detecting…</Badge>
          ) : p.result ? (
            <>
              <Badge>{p.result.corners.length} corners</Badge>
              <Badge>{p.result.timeMs.toFixed(1)} ms</Badge>
            </>
          ) : null}
        </div>

        {(
          <>
            <Section title="Detector">
              <Field
                label="Preset"
                annotation={
                  <InfoHint>
                    By the size of the squares in the image. Chessboard: Fast 14 px, Balanced 7 px, Thorough 5 px and more. ChArUco: 80, 40 and
                    20 px and more. PuzzleBoard squares below 20 px need Thorough.
                  </InfoHint>
                }
              >
                <Select
                  value={s.preset}
                  onValueChange={(v) => p.onSettings({ preset: v as Preset, threshold: defaultThreshold(v as Preset) })}
                  options={[
                    { value: "fast", label: "Fast" },
                    { value: "balanced", label: "Balanced (default)" },
                    { value: "thorough", label: "Thorough" },
                  ]}
                />
              </Field>
              <Field
                label="Orientation"
                annotation={<InfoHint>RingFit fits a 16-sample ring; DiskFit fits every pixel around the corner: slower, more accurate on overexposed or warped boards.</InfoHint>}
              >
                <Select
                  value={s.orientation}
                  onValueChange={(v) => p.onSettings({ orientation: v as OrientationKind })}
                  options={[
                    { value: "ringFit", label: "Ring fit" },
                    { value: "diskFit", label: "Disk fit" },
                  ]}
                />
              </Field>
              <Field
                label="Threshold"
                annotation={
                  <InfoHint>
                    Absolute response floor: corners are kept when their raw ChESS response exceeds this value.
                  </InfoHint>
                }
                as="group"
              >
                <Slider
                  aria-label="Threshold"
                  value={s.threshold}
                  min={0}
                  max={200}
                  step={1}
                  readout={s.threshold.toFixed(0)}
                  onValueChange={(v) => p.onSettings({ threshold: v })}
                />
              </Field>
            </Section>

            <Section title="Layers">
              <div className="flex flex-col gap-1.5">
                <LayerCheckbox id="corners" label="Corners (colored by response)" p={p} />
                <LayerCheckbox id="axes" label="Orientation axes" swatch={OVERLAY_COLORS.axis0} p={p} />
                <LayerCheckbox id="wedges" label="Axis fit-error wedges" swatch={OVERLAY_COLORS.axis1} p={p} />
                <LayerCheckbox id="heatmap" label="Response heatmap" swatch={OVERLAY_COLORS.heatmap} p={p} />
              </div>
            </Section>
          </>
        )}
      </div>
    </DensityProvider>
  );
}

function LayerCheckbox({ id, label, swatch, p }: { id: LayerId; label: string; swatch?: string; p: InspectorProps }) {
  return (
    <Checkbox
      checked={p.visible[id]}
      onCheckedChange={(on) => p.onVisible(id, on)}
      label={
        <span className="inline-flex items-center gap-2">
          {swatch && <span className="size-2.5 shrink-0 rounded-[2px]" style={{ background: swatch }} aria-hidden />}
          {label}
        </span>
      }
    />
  );
}
