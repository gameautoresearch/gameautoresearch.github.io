import { useMemo, useRef, useState } from "react";
import { useAgentView } from "../../view";
import { Table } from "../shared/text";
import { CMYK } from "./colors";
import { useWidth } from "./Frontier13";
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

// Right-margin labels for the latest frontier leaders (wide layout).
const MARGIN_KEYS = new Set(["gem4n", "astra63"]);

type InlineCfg = {
  dx: number;
  dy: number;
  anchor: "start" | "middle" | "end";
  narrowOnly?: boolean;
  wideOnly?: boolean;
};

// Clean inline callouts placed in open sky beside frontier-setting models.
const INLINE_LABELS: Record<string, InlineCfg> = {
  astra63: { dx: -11, dy: 4, anchor: "end", narrowOnly: true },
  gem4n: { dx: -11, dy: -6, anchor: "end", narrowOnly: true },
  fable: { dx: -11, dy: 2, anchor: "end", wideOnly: true },
  astra: { dx: -10, dy: -9, anchor: "end" },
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

function layoutLabels(
  items: { key: string; targetY: number }[],
  minGap: number,
  minY: number,
  maxY: number,
) {
  const out = items
    .map((i) => ({ ...i, y: i.targetY }))
    .sort((a, b) => a.targetY - b.targetY);
  for (let pass = 0; pass < 8; pass++) {
    for (let i = 1; i < out.length; i++) {
      const overlap = out[i - 1].y + minGap - out[i].y;
      if (overlap > 0) {
        out[i - 1].y -= overlap / 2;
        out[i].y += overlap / 2;
      }
    }
    if (out.length && out[0].y < minY) {
      const shift = minY - out[0].y;
      for (const item of out) item.y += shift;
    }
    if (out.length && out[out.length - 1].y > maxY) {
      const shift = out[out.length - 1].y - maxY;
      for (const item of out) item.y -= shift;
    }
  }
  return new Map(out.map((i) => [i.key, i.y]));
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

  // Monotone running-best frontier across all 31 releases.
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
          "Compute advantage vs Oct 2026 frontier avg",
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

  const H = narrow ? 292 : 347;
  const m = { l: 42, r: narrow ? 18 : 162, t: 10, b: 36 };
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

  const marginModels = points
    .filter((row) => MARGIN_KEYS.has(row.key))
    .sort((a, b) => b.summary.multiplier - a.summary.multiplier);
  const marginY = layoutLabels(
    marginModels.map((row) => ({
      key: row.key,
      targetY: sy(row.summary.multiplier),
    })),
    24,
    m.t + 12,
    sy(0) - 20,
  );

  const hovered = hoverKey
    ? points.find((r) => r.key === hoverKey) ?? null
    : null;
  const hoverPos = hovered
    ? { x: sx(parseUtc(hovered.date)), y: sy(hovered.summary.multiplier) }
    : null;

  // Draw order: Polytopia-only first, 2–3 task second, 5-task on top, hovered very top.
  const tierRank = (p: TimelinePoint) =>
    p.key === hoverKey ? 3 : p.tier === "full" ? 2 : p.tier === "partial" ? 1 : 0;
  const drawOrder = [...points].sort(
    (a, b) =>
      tierRank(a) - tierRank(b) || a.summary.multiplier - b.summary.multiplier,
  );

  const yOne = sy(1);

  return (
    <div className="ar-ct" ref={ref}>
      <div className="ar-ct-axis-title">
        Estimated relative compute advantage vs Oct 2026 frontier avg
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
          <text x={m.l + 8} y={yOne - 7} className="ar-ct-ref-main">
            {narrow ? "Oct avg (1×)" : "Oct 2026 frontier avg (1×)"}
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

          {/* Model points */}
          {drawOrder.map((row) => {
            const cx = sx(parseUtc(row.date));
            const cy = sy(row.summary.multiplier);
            const isHovered = hoverKey === row.key;
            const dimmed = hoverKey !== null && !isHovered;
            const isFull = row.tier === "full";
            const isPartial = row.tier === "partial";
            const accent = isFull || isPartial ? CMYK.cDeep : "#8f8f88";
            const r = isHovered
              ? isFull
                ? 7
                : 6
              : isFull
                ? 5.5
                : isPartial
                  ? 4.6
                  : 3.6;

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
                <circle cx={cx} cy={cy} r={14} fill="transparent" />
                {isHovered && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={10}
                    fill="none"
                    stroke={accent}
                    strokeWidth={1.6}
                    strokeOpacity={0.55}
                  />
                )}
                {isPartial ? (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill="#fff"
                    stroke={CMYK.cDeep}
                    strokeWidth={1.85}
                    strokeOpacity={isHovered ? 1 : 0.85}
                  />
                ) : (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill={isFull ? CMYK.cDeep : "#9e9e97"}
                    fillOpacity={isHovered ? 1 : isFull ? 0.95 : 0.72}
                    stroke="#fff"
                    strokeWidth={isFull ? 1.5 : 1.1}
                  />
                )}
              </g>
            );
          })}

          {/* Inline frontier callouts in open space */}
          {points.map((row) => {
            const cfg = INLINE_LABELS[row.key];
            if (!cfg) return null;
            if (cfg.narrowOnly && !narrow) return null;
            if (cfg.wideOnly && narrow) return null;
            const cx = sx(parseUtc(row.date));
            const cy = sy(row.summary.multiplier);
            const dimmed = hoverKey !== null && hoverKey !== row.key;
            return (
              <text
                key={`lbl-${row.key}`}
                x={cx + cfg.dx}
                y={cy + cfg.dy}
                textAnchor={cfg.anchor}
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

          {/* Right-margin labels for the latest frontier milestones */}
          {!narrow &&
            marginModels.map((row) => {
              const cx = sx(parseUtc(row.date));
              const cy = sy(row.summary.multiplier);
              const ly = marginY.get(row.key) ?? cy;
              const xLabel = m.l + plotW + 14;
              const leader = `M${(cx + 7).toFixed(1)},${cy.toFixed(1)}L${(xLabel - 5).toFixed(1)},${ly.toFixed(1)}`;
              const dimmed = hoverKey !== null && hoverKey !== row.key;
              return (
                <g
                  key={`mlbl-${row.key}`}
                  style={{ opacity: dimmed ? 0.32 : 1 }}
                >
                  <path
                    d={leader}
                    fill="none"
                    stroke={CMYK.cDeep}
                    strokeWidth={1.1}
                    strokeOpacity={0.45}
                  />
                  <text
                    x={xLabel}
                    y={ly}
                    dominantBaseline="middle"
                    className="ar-ct-lbl"
                  >
                    {row.model}
                    <tspan className="ar-ct-lbl-val">
                      {" "}
                      {fmtShortMult(row.summary.multiplier)}
                    </tspan>
                  </text>
                </g>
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
