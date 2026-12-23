import { useMemo, useRef, useState } from "react";
import { useAgentView } from "../../view";
import { Table } from "../shared/text";
import { CMYK } from "./colors";
import { useWidth } from "./Frontier13";
import { LAB_ICON } from "./lab-icons";
import {
  TRAINING_TASKS,
  fmtMult,
  trainingSummary,
  type TrainingSummary,
} from "./TopScore";
import raw from "./capability-timeline.json";

type LabKey =
  | "openai"
  | "anthropic"
  | "google"
  | "deepseek"
  | "moonshot"
  | "meta"
  | "tencent"
  | "zai"
  | "thinking";

type ModelRow = {
  key: string;
  model: string;
  short: string;
  lab: LabKey;
  date: string;
  grade: number;
  finalElo: number;
  finalMult: number | null;
  plotMult: number;
  bestElo: number;
  bestMult: number | null;
  bestPlotMult: number;
  note?: string;
};

type TimelinePoint = ModelRow & {
  summary: TrainingSummary;
  tier: "full" | "partial" | "single";
};

const DATA = raw as unknown as {
  floorMult: number;
  models: ModelRow[];
};

const LAB_NAME: Record<LabKey, string> = {
  openai: "OpenAI",
  anthropic: "Anthropic",
  google: "Google",
  deepseek: "DeepSeek",
  moonshot: "Moonshot",
  meta: "Meta",
  tencent: "Tencent",
  zai: "Z.ai",
  thinking: "Thinking Machines",
};

type LabelCfg = {
  dx: number;
  dy: number;
};

// Callouts for the frontier-setting models, right-aligned at an offset from the icon.
const LABELS: Record<string, LabelCfg> = {
  opus56: { dx: -27, dy: 4 },
  astra63: { dx: -19, dy: 4 },
  gem4n: { dx: 12, dy: -20 },
  fable: { dx: -19, dy: 2 },
  astra: { dx: -17, dy: -10 },
};

const parseUtc = (iso: string) => {
  const [y, m, d] = iso.split("-").map(Number);
  return Date.UTC(y, m - 1, d);
};

const fmtDate = (iso: string) =>
  new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });

const fmtMultValue = (x: number) => {
  if (x >= 9.95) return `${Math.round(x)}×`;
  if (x >= 0.095) return `${x.toFixed(1)}×`;
  if (x >= 0.0095) return `${x.toFixed(2)}×`;
  return "<0.01×";
};

const fmtShortMult = (x: number) =>
  x >= 9.95 ? `${Math.round(x)}×` : `${x.toFixed(1)}×`;

type IconNode = { key: string; x: number; y: number; size: number };

// Icons are bigger than dots, so overlapping ones are pushed apart, mostly sideways: a few days off matters less
// than a wrong multiplier. Labelled models stay exactly on their data point.
function spreadIcons(nodes: IconNode[], maxY: number) {
  const out = nodes.map((n) => ({ ...n, pinned: n.key in LABELS }));
  for (let pass = 0; pass < 300; pass++) {
    for (let i = 0; i < out.length; i++) {
      for (let j = i + 1; j < out.length; j++) {
        const a = out[i];
        const b = out[j];
        if (a.pinned && b.pinned) continue;
        const dx = b.x - a.x || 1;
        const dy = b.y - a.y;
        const d = Math.hypot(dx, dy);
        const gap = (a.size + b.size) / 2 + 0.5 - d;
        if (gap <= 0) continue;
        const wa = a.pinned ? 0 : b.pinned ? 1 : 0.5;
        const px = (dx / d) * gap;
        const py = (dy / d) * gap * 0.03;
        a.x -= px * wa;
        a.y -= py * wa;
        b.x += px * (1 - wa);
        b.y += py * (1 - wa);
      }
    }
    for (const n of out) if (!n.pinned) n.y = Math.min(n.y, maxY);
  }
  return new Map(out.map((n) => [n.key, n]));
}

export default function CapabilityTimeline() {
  const agent = useAgentView();
  const ref = useRef<HTMLDivElement>(null);
  const W = useWidth(ref);
  const narrow = W < 540;
  const [hoverKey, setHoverKey] = useState<string | null>(null);

  const points = useMemo<TimelinePoint[]>(() => {
    const out: TimelinePoint[] = [];
    for (const row of DATA.models) {
      const summary = trainingSummary(row.model, row.finalElo);
      if (!summary) continue;
      const tier = summary.full
        ? "full"
        : summary.n > 1
          ? "partial"
          : "single";
      out.push({ ...row, summary, tier });
    }
    return out.sort(
      (a, b) =>
        a.date.localeCompare(b.date) ||
        a.summary.multiplier - b.summary.multiplier,
    );
  }, []);

  // Monotone running-best frontier across releases.
  const frontier = useMemo(() => {
    const byDate = new Map<number, number>();
    for (const row of points) {
      const t = parseUtc(row.date);
      const v = row.summary.multiplier;
      const prev = byDate.get(t);
      if (prev === undefined || v > prev) byDate.set(t, v);
    }
    const ordered = [...byDate.entries()].sort((a, b) => a[0] - b[0]);
    const out: { t: number; v: number }[] = [];
    let best = -Infinity;
    for (const [t, v] of ordered) {
      if (v > best) {
        best = v;
        out.push({ t, v });
      }
    }
    return out;
  }, [points]);

  if (agent) {
    return (
      <Table
        head={[
          "Model",
          "Lab",
          "Released",
          "Compute advantage vs Reference average",
          "±1 SE",
          "Tasks",
          "Per-task multipliers",
        ]}
        align={["l", "l", "l", "r", "r", "r", "l"]}
        rows={points.map((m) => [
          m.model,
          LAB_NAME[m.lab],
          fmtDate(m.date),
          fmtMultValue(m.summary.multiplier),
          m.summary.n > 1
            ? `${fmtMultValue(m.summary.lo)}–${fmtMultValue(m.summary.hi)}`
            : "—",
          `${m.summary.n} / ${TRAINING_TASKS.length}`,
          m.summary.tasks
            .map((t) => `${t.label}: ${fmtMult(t.multiplier)}`)
            .join("; "),
        ])}
      />
    );
  }

  const H = narrow ? 300 : 400;
  const m = { l: 42, r: 18, t: 14, b: 36 };
  const plotW = W - m.l - m.r;
  const plotH = H - m.t - m.b;

  const tMin = Date.UTC(2026, 0, 22);
  const endT = Math.max(...points.map((row) => parseUtc(row.date)));
  const tMax = endT + 7 * 86400000;
  const yMax = 8.6;

  const sx = (t: number) => m.l + ((t - tMin) / (tMax - tMin)) * plotW;
  const sy = (x: number) => m.t + ((yMax - x) / yMax) * plotH;

  const monthTicks = narrow
    ? [
        { t: Date.UTC(2026, 1, 1), label: "Feb" },
        { t: Date.UTC(2026, 4, 1), label: "May" },
        { t: Date.UTC(2026, 7, 1), label: "Aug" },
        { t: endT, label: "Dec 2026" },
      ]
    : [
        { t: Date.UTC(2026, 1, 1), label: "Feb" },
        { t: Date.UTC(2026, 3, 1), label: "Apr" },
        { t: Date.UTC(2026, 5, 1), label: "Jun" },
        { t: Date.UTC(2026, 7, 1), label: "Aug" },
        { t: Date.UTC(2026, 9, 1), label: "Oct" },
        { t: endT, label: "Dec 2026" },
      ];

  const yTicks = [0, 1, 2, 4, 6, 8];

  const stepLine = (() => {
    if (!frontier.length) return "";
    const x0 = sx(frontier[0].t);
    const y0 = sy(frontier[0].v);
    let line = `M${x0.toFixed(1)},${y0.toFixed(1)}`;
    for (let i = 1; i < frontier.length; i++) {
      line += `H${sx(frontier[i].t).toFixed(1)}V${sy(frontier[i].v).toFixed(1)}`;
    }
    line += `H${sx(endT).toFixed(1)}`;
    return line;
  })();

  const icons = spreadIcons(
    points.map((row) => ({
      key: row.key,
      x: sx(parseUtc(row.date)),
      y: sy(row.summary.multiplier),
      size: row.key in LABELS ? (narrow ? 18 : 26) : narrow ? 11 : 18,
    })),
    sy(0),
  );

  const hovered = hoverKey
    ? points.find((r) => r.key === hoverKey) ?? null
    : null;
  const hoverPos = hovered ? icons.get(hovered.key)! : null;

  // Labelled models on top. The order ignores hover: moving nodes would interrupt their fade.
  const drawOrder = [...points].sort(
    (a, b) => Number(a.key in LABELS) - Number(b.key in LABELS),
  );

  const yOne = sy(1);

  return (
    <div className="ar-ct" ref={ref}>
      <div className="ar-ct-axis-title">
        Relative compute advantage for equivalent game Elo
      </div>
      <div className="viz ar-ct-plot">
        <svg
          width={W}
          height={H}
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`Estimated training-compute advantage across available RL tasks for ${points.length} models by release date from February to December 2026`}
        >
          {/* Horizontal gridlines & Y-axis */}
          {yTicks.map((v) => {
            const y = sy(v);
            return (
              <g key={v}>
                {v !== 1 && (
                  <line
                    x1={m.l}
                    x2={m.l + plotW}
                    y1={y}
                    y2={y}
                    className={v === 0 ? "viz-zero" : "viz-grid"}
                  />
                )}
                <text
                  x={m.l - 8}
                  y={y}
                  textAnchor="end"
                  dominantBaseline="middle"
                  className="viz-axis"
                  style={
                    v === 1
                      ? { fill: CMYK.cDeep, fontWeight: 600 }
                      : undefined
                  }
                >
                  {v}×
                </text>
              </g>
            );
          })}

          {/* 1x reference line */}
          <line
            x1={m.l}
            x2={m.l + plotW}
            y1={yOne}
            y2={yOne}
            stroke={CMYK.cDeep}
            strokeOpacity={0.6}
            strokeWidth={1.25}
            strokeDasharray="5 4"
          />
          <text x={m.l + 8} y={narrow ? yOne + 15 : yOne - 7} className="ar-ct-ref-main">
            {narrow ? "Reference (1×)" : "Reference average (1×)"}
          </text>

          {/* Running-best frontier step curve */}
          <path
            d={stepLine}
            fill="none"
            stroke={CMYK.cDeep}
            strokeWidth={2.1}
            strokeOpacity={0.9}
          />

          {/* X-axis ticks */}
          {monthTicks.map(({ t, label }) => {
            const x = sx(t);
            return (
              <g key={label}>
                <line
                  x1={x}
                  x2={x}
                  y1={sy(0)}
                  y2={sy(0) + 5}
                  stroke="#cfcfca"
                />
                <text
                  x={x}
                  y={sy(0) + 21}
                  textAnchor={label.includes("2026") ? "end" : "middle"}
                  className="viz-axis"
                >
                  {label}
                </text>
              </g>
            );
          })}

          {/* White backings sit under every icon, so no icon cuts into its neighbour */}
          {[...icons.values()].map((n) => (
            <circle
              key={n.key}
              cx={n.x}
              cy={n.y}
              r={n.size / 2 + 1.5}
              fill="#fff"
            />
          ))}

          {/* Models, drawn as their lab's logo */}
          {drawOrder.map((row) => {
            const { x: cx, y: cy, size } = icons.get(row.key)!;
            const isHovered = hoverKey === row.key;
            const dimmed = hoverKey !== null && !isHovered;
            // The Thinking Machines logo ships on a pale tile: zoom to the mark itself.
            const zoom = row.lab === "thinking" ? 1.35 : 1;

            return (
              <g
                key={row.key}
                className="ar-ct-pt"
                tabIndex={0}
                role="button"
                aria-label={`${row.model}, released ${fmtDate(row.date)}, estimated compute advantage ${fmtMultValue(row.summary.multiplier)} across ${row.summary.n} of ${TRAINING_TASKS.length} RL tasks`}
                onMouseEnter={() => setHoverKey(row.key)}
                onMouseLeave={() =>
                  setHoverKey((k) => (k === row.key ? null : k))
                }
                onFocus={() => setHoverKey(row.key)}
                onBlur={() => setHoverKey((k) => (k === row.key ? null : k))}
                onClick={() =>
                  setHoverKey((k) => (k === row.key ? null : row.key))
                }
                style={{ opacity: dimmed ? 0.32 : 1 }}
              >
                <circle
                  cx={cx}
                  cy={cy}
                  r={size / 2 + 1}
                  fill="transparent"
                />
                {isHovered && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={size / 2 + 3}
                    fill="none"
                    stroke={CMYK.cDeep}
                    strokeWidth={1.6}
                    strokeOpacity={0.55}
                  />
                )}
                <svg
                  x={cx - size / 2}
                  y={cy - size / 2}
                  width={size}
                  height={size}
                  style={{ overflow: "hidden" }}
                >
                  <image
                    href={LAB_ICON[row.lab]}
                    x={(size * (1 - zoom)) / 2}
                    y={(size * (1 - zoom)) / 2}
                    width={size * zoom}
                    height={size * zoom}
                  />
                </svg>
              </g>
            );
          })}

          {/* Frontier callouts */}
          {points.map((row) => {
            const cfg = LABELS[row.key];
            if (!cfg) return null;
            const { dx, dy } = cfg;
            const cx = sx(parseUtc(row.date));
            const cy = sy(row.summary.multiplier);
            const dimmed = hoverKey !== null && hoverKey !== row.key;
            return (
              <text
                key={`lbl-${row.key}`}
                x={cx + dx}
                y={cy + dy}
                textAnchor="end"
                className="ar-ct-lbl"
                style={{ opacity: dimmed ? 0.32 : 1 }}
              >
                {row.model}
                <tspan className="ar-ct-lbl-val">
                  {" "}
                  {fmtShortMult(row.summary.multiplier)}
                </tspan>
              </text>
            );
          })}
        </svg>

        {/* Floating tooltip on hover / focus / tap */}
        {hovered && hoverPos && (
          <div
            className="viz-tip ar-ct-tip"
            style={{
              left: Math.min(
                Math.max(
                  8,
                  hoverPos.x > W * 0.56 ? hoverPos.x - 252 : hoverPos.x + 14,
                ),
                Math.max(8, W - 248),
              ),
              top: hoverPos.y < 145 ? hoverPos.y + 14 : hoverPos.y - 10,
              transform: hoverPos.y < 145 ? "none" : "translateY(-100%)",
            }}
            role="status"
          >
            <strong>{hovered.model}</strong>
            <span className="ar-ct-tip-meta">
              {LAB_NAME[hovered.lab]} · {fmtDate(hovered.date)}
            </span>
            <span>
              Compute advantage:{" "}
              <b>{fmtMultValue(hovered.summary.multiplier)}</b>{" "}
              <small>
                (
                {hovered.summary.n === 1
                  ? "Polytopia only"
                  : `${hovered.summary.n}/${TRAINING_TASKS.length} RL tasks`}
                )
              </small>
            </span>
            {hovered.summary.n > 1 && (
              <span className="ar-ct-tip-se">
                ±1 SE across tasks:{" "}
                <b>
                  {fmtMultValue(hovered.summary.lo)}–
                  {fmtMultValue(hovered.summary.hi)}
                </b>
              </span>
            )}
            <div className="ar-ct-tip-tasks">
              {hovered.summary.tasks.map((t) => (
                <div key={t.id}>
                  <span>{t.label}</span>
                  <b>{fmtMult(t.multiplier)}</b>
                </div>
              ))}
            </div>
            {hovered.summary.n === 1 && hovered.note && (
              <em>{hovered.note}</em>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
