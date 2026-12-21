import { useRef, useState } from "react";
import { useAgentView } from "../../view";
import { Table } from "../shared/text";
import raw from "./budget.json";
import { modelStyle } from "./colors";
import { useWidth } from "./Frontier13";
import {
  TRAINING_TASKS,
  fmtMult,
  trainingSummary,
  type TrainingSummary,
} from "./TopScore";

type PokeSkillModel = {
  model: string;
  skill: number;
  skillCi: [number, number];
  lead: number;
  ci: [number, number];
};

const DATA = raw as unknown as {
  pokeSkill: {
    rule: number;
    items: number;
    models: PokeSkillModel[];
  };
};

type ScatterPoint = {
  model: string;
  skill: number;
  skillCi: [number, number];
  training: TrainingSummary;
};

function markColor(model: string) {
  const c = modelStyle(model).color;
  return c === "#b5b5b5" || c === "#bdbdbd" || c === "#9a9a9a" ? "#575752" : c;
}

function linearFit(xs: number[], ys: number[]) {
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  const r = sxy / Math.sqrt(sxx * syy);
  return { intercept, slope, r, r2: r * r };
}

function spearmanRho(xs: number[], ys: number[]) {
  const rankOf = (vals: number[]) => {
    const sorted = vals.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const out = new Array<number>(vals.length);
    for (let i = 0; i < sorted.length; ) {
      let j = i;
      while (j + 1 < sorted.length && sorted[j + 1].v === sorted[i].v) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) out[sorted[k].i] = avg;
      i = j + 1;
    }
    return out;
  };
  return linearFit(rankOf(xs), rankOf(ys)).r;
}

const POINTS: ScatterPoint[] = DATA.pokeSkill.models
  .map((mo) => {
    const training = trainingSummary(mo.model);
    return training
      ? { model: mo.model, skill: mo.skill, skillCi: mo.skillCi, training }
      : null;
  })
  .filter((p): p is ScatterPoint => p !== null)
  .sort((a, b) => a.skill - b.skill);

const FULL_POINTS = POINTS.filter((p) => p.training.full);
const FIT_ALL = linearFit(
  POINTS.map((p) => p.skill),
  POINTS.map((p) => p.training.log2),
);
const FIT_FULL = linearFit(
  FULL_POINTS.map((p) => p.skill),
  FULL_POINTS.map((p) => p.training.log2),
);
const RHO_ALL = spearmanRho(
  POINTS.map((p) => p.skill),
  POINTS.map((p) => p.training.log2),
);

export const forecastScatterStats = {
  n: POINTS.length,
  nFull: FULL_POINTS.length,
  nTasks: TRAINING_TASKS.length,
  r: FIT_ALL.r,
  r2: FIT_ALL.r2,
  rho: RHO_ALL,
  rFull: FIT_FULL.r,
  r2Full: FIT_FULL.r2,
};

type LabelPlacement = {
  dx: number;
  dy: number;
  anchor: "start" | "middle" | "end";
  narrowShow?: boolean;
  narrow?: { dx: number; dy: number; anchor: "start" | "middle" | "end" };
};

// Hand-tuned collision-free offsets for all 14 models in Figure 7 (log2 compute advantage y-axis).
const LABEL_POS: Record<string, LabelPlacement> = {
  "GPT-6.3 Astra": {
    dx: -10,
    dy: 4,
    anchor: "end",
    narrowShow: true,
  },
  "Gemini 4 Neon": {
    dx: 10,
    dy: 4,
    anchor: "start",
    narrowShow: true,
    narrow: { dx: 0, dy: -12, anchor: "middle" },
  },
  "Claude Fable 5.2": { dx: -10, dy: 4, anchor: "end", narrowShow: true },
  "Gemini 4 Carbon": { dx: -10, dy: 14, anchor: "end" },
  "GPT-6.2 Sol": { dx: -10, dy: 4, anchor: "end" },
  "GPT-6.2 Astra": {
    dx: 0,
    dy: -12,
    anchor: "middle",
    narrowShow: true,
    narrow: { dx: -8, dy: -12, anchor: "end" },
  },
  "GPT-6 Astra": { dx: 10, dy: -2, anchor: "start" },
  "Claude Opus 5.5": { dx: -10, dy: 4, anchor: "end" },
  "GPT-6.1 Sol": { dx: 10, dy: 12, anchor: "start" },
  "Gemini 4 Hydrogen": { dx: 10, dy: 4, anchor: "start" },
  "Meta Muse Wonder": { dx: 10, dy: 4, anchor: "start" },
  "Tencent Hy4": { dx: -10, dy: 4, anchor: "end" },
  "DeepSeek V4.1 Flash": { dx: 10, dy: 4, anchor: "start" },
  "Kimi K3.1 Pro": { dx: 10, dy: 4, anchor: "start", narrowShow: true },
  "GLM-5.3": { dx: 10, dy: 4, anchor: "start", narrowShow: true },
};

export default function ForecastScatter() {
  const agent = useAgentView();
  const ref = useRef<HTMLDivElement>(null);
  const W = useWidth(ref);
  const [hoverModel, setHoverModel] = useState<string | null>(null);

  if (agent) {
    return (
      <Table
        head={[
          "Model",
          "Forecast skill",
          "Compute advantage vs Oct 2026 frontier avg",
          "±1 SE range",
          "Training tasks",
        ]}
        align={["l", "r", "r", "r", "r"]}
        rows={[...POINTS]
          .sort((a, b) => b.training.multiplier - a.training.multiplier)
          .map((p) => [
            p.model,
            p.skill.toFixed(2),
            fmtMult(p.training.multiplier, true),
            `${fmtMult(p.training.lo, true)}–${fmtMult(p.training.hi, true)}`,
            `${p.training.n} / ${TRAINING_TASKS.length}`,
          ])}
      />
    );
  }

  const narrow = W < 520;
  const H = narrow ? 320 : 390;
  const m = { l: 50, r: narrow ? 20 : 28, t: 28, b: 46 };
  const plotW = W - m.l - m.r;
  const plotH = H - m.t - m.b;

  const X0 = 0.14;
  const X1 = 0.45;
  const Y0 = -4.2; // ~1/18×
  const Y1 = 3.45; // ~11× (fits GPT-6.3 Astra at 8.05×)

  const sx = (v: number) => m.l + ((v - X0) / (X1 - X0)) * plotW;
  const sy = (l2: number) => m.t + ((Y1 - l2) / (Y1 - Y0)) * plotH;

  const xTicks = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45];
  const yTicks: [number, string][] = [
    [-4, "1/16×"],
    [-3, "1/8×"],
    [-2, "1/4×"],
    [-1, "1/2×"],
    [0, "1×"],
    [1, "2×"],
    [2, "4×"],
    [3, "8×"],
  ];
  const fitX0 = 0.175;
  const fitX1 = 0.425;
  const baseline = DATA.pokeSkill.rule;

  const hovered = hoverModel
    ? POINTS.find((p) => p.model === hoverModel) ?? null
    : null;
  const hoverPos = hovered
    ? { x: sx(hovered.skill), y: sy(hovered.training.log2) }
    : null;

  const drawOrder = [...POINTS].sort((a, b) => {
    const rank = (p: ScatterPoint) =>
      p.model === hoverModel ? 2 : p.training.full ? 1 : 0;
    return rank(a) - rank(b);
  });

  return (
    <div className="viz ar-fs" ref={ref}>
      <div className="viz-legend ar-fs-legend">
        <span>
          <i className="dot" />
          All {TRAINING_TASKS.length} training tasks ({FULL_POINTS.length}{" "}
          models)
        </span>
        <span>
          <i className="dot open" />
          2–3 training tasks ({POINTS.length - FULL_POINTS.length} models)
        </span>
        <span>
          <i className="dashed" style={{ color: "#5e5e59" }} />
          Log-linear fit (r = {FIT_ALL.r.toFixed(2)}, R² ={" "}
          {FIT_ALL.r2.toFixed(2)})
        </span>
      </div>

      <div className="ar-fs-plot">
        <svg
          width={W}
          height={H}
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`Scatterplot of forecast skill versus estimated compute advantage across ${POINTS.length} models (r = ${FIT_ALL.r.toFixed(2)}, R² = ${FIT_ALL.r2.toFixed(2)})`}
        >
          {/* Y-axis gridlines & labels */}
          {yTicks.map(([l2, label]) => {
            const y = sy(l2);
            const isRef = l2 === 0;
            return (
              <g key={label}>
                <line
                  x1={m.l}
                  x2={m.l + plotW}
                  y1={y}
                  y2={y}
                  className={isRef ? undefined : "viz-grid"}
                  stroke={isRef ? "#c0c0b8" : undefined}
                  strokeWidth={isRef ? 1.15 : undefined}
                  strokeDasharray={isRef ? "4 4" : undefined}
                />
                <text
                  x={m.l - 9}
                  y={y}
                  textAnchor="end"
                  dominantBaseline="middle"
                  className="ar-fs-tick"
                  style={isRef ? { fontWeight: 650, fill: "#222" } : undefined}
                >
                  {label}
                </text>
              </g>
            );
          })}

          {/* X-axis gridlines & labels */}
          {xTicks.map((t) => {
            const x = sx(t);
            const showLabel = !narrow || Math.round(t * 100) % 10 === 0;
            return (
              <g key={t}>
                <line
                  x1={x}
                  x2={x}
                  y1={m.t}
                  y2={m.t + plotH}
                  className="viz-grid"
                />
                {showLabel && (
                  <text
                    x={x}
                    y={m.t + plotH + 19}
                    textAnchor="middle"
                    className="ar-fs-tick"
                  >
                    {t.toFixed(2)}
                  </text>
                )}
              </g>
            );
          })}

          {/* Axes titles */}
          <text x={m.l} y={m.t - 11} className="ar-fs-axis-title">
            Estimated relative compute advantage vs Oct 2026 frontier avg
          </text>
          <text
            x={m.l + plotW / 2}
            y={H - 4}
            textAnchor="middle"
            className="ar-fs-axis-title"
          >
            Forecast skill
          </text>

          {/* Forecast baseline vertical line */}
          <line
            x1={sx(baseline)}
            x2={sx(baseline)}
            y1={m.t}
            y2={m.t + plotH}
            stroke="#555"
            strokeOpacity={0.55}
            strokeWidth={1.25}
            strokeDasharray="3 4"
          />
          <text
            x={sx(baseline) - 6}
            y={m.t + 13}
            className="ar-fs-ref"
            textAnchor="end"
          >
            Baseline ({baseline.toFixed(2)})
          </text>

          {/* OLS trend line in log2 space */}
          <line
            x1={sx(fitX0)}
            x2={sx(fitX1)}
            y1={sy(FIT_ALL.intercept + FIT_ALL.slope * fitX0)}
            y2={sy(FIT_ALL.intercept + FIT_ALL.slope * fitX1)}
            stroke="#3d3d39"
            strokeOpacity={0.55}
            strokeWidth={1.8}
            strokeDasharray="6 4"
          />

          {/* Summary stat callout */}
          <text
            x={m.l + plotW - 6}
            y={m.t + plotH - 24}
            textAnchor="end"
            className="ar-fs-stat"
          >
            r = {FIT_ALL.r.toFixed(2)} · R² = {FIT_ALL.r2.toFixed(2)}
          </text>
          <text
            x={m.l + plotW - 6}
            y={m.t + plotH - 8}
            textAnchor="end"
            className="ar-fs-stat-sub"
          >
            Spearman ρ = {RHO_ALL.toFixed(2)} (n = {POINTS.length})
          </text>

          {/* Hovered uncertainty crosshairs */}
          {hovered &&
            (() => {
              const cx = sx(hovered.skill);
              const cy = sy(hovered.training.log2);
              const col = markColor(hovered.model);
              const xLo = sx(Math.max(X0, hovered.skillCi[0]));
              const xHi = sx(Math.min(X1, hovered.skillCi[1]));
              const yLo = sy(
                Math.max(Y0, hovered.training.log2 - hovered.training.seLog2),
              );
              const yHi = sy(
                Math.min(Y1, hovered.training.log2 + hovered.training.seLog2),
              );
              return (
                <g className="ar-fs-err" pointerEvents="none">
                  <line
                    x1={xLo}
                    x2={xHi}
                    y1={cy}
                    y2={cy}
                    stroke={col}
                    strokeOpacity={0.42}
                    strokeWidth={2.2}
                    strokeLinecap="round"
                  />
                  <line
                    x1={cx}
                    x2={cx}
                    y1={yLo}
                    y2={yHi}
                    stroke={col}
                    strokeOpacity={0.42}
                    strokeWidth={2.2}
                    strokeLinecap="round"
                  />
                </g>
              );
            })()}

          {/* Data points */}
          {drawOrder.map((p) => {
            const cx = sx(p.skill);
            const cy = sy(p.training.log2);
            const col = markColor(p.model);
            const isHovered = hoverModel === p.model;
            const dimmed = hoverModel !== null && !isHovered;
            const r = isHovered ? 7.2 : p.training.full ? 5.8 : 5.2;

            return (
              <g
                key={p.model}
                className="ar-fs-pt"
                tabIndex={0}
                role="button"
                aria-label={`${p.model}: forecast skill ${p.skill.toFixed(2)}, compute advantage ${fmtMult(p.training.multiplier, true)} across ${p.training.n} training tasks`}
                onMouseEnter={() => setHoverModel(p.model)}
                onMouseLeave={() =>
                  setHoverModel((k) => (k === p.model ? null : k))
                }
                onFocus={() => setHoverModel(p.model)}
                onBlur={() => setHoverModel((k) => (k === p.model ? null : k))}
                onClick={() =>
                  setHoverModel((k) => (k === p.model ? null : p.model))
                }
                style={{ opacity: dimmed ? 0.35 : 1 }}
              >
                <circle cx={cx} cy={cy} r={14} fill="transparent" />
                {isHovered && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={10.5}
                    fill="none"
                    stroke={col}
                    strokeWidth={1.6}
                    strokeOpacity={0.5}
                  />
                )}
                {p.training.full ? (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill={col}
                    stroke="#fff"
                    strokeWidth={1.6}
                  />
                ) : (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill="#fff"
                    stroke={col}
                    strokeWidth={2.2}
                  />
                )}
              </g>
            );
          })}

          {/* Direct model labels */}
          {POINTS.map((p) => {
            const cfg = LABEL_POS[p.model] ?? {
              dx: 9,
              dy: 4,
              anchor: "start" as const,
            };
            const isHovered = hoverModel === p.model;
            if (narrow && !cfg.narrowShow && !isHovered) return null;
            const pos = narrow && cfg.narrow ? cfg.narrow : cfg;
            const dimmed = hoverModel !== null && !isHovered;
            const cx = sx(p.skill);
            const cy = sy(p.training.log2);
            return (
              <text
                key={`lbl-${p.model}`}
                x={cx + pos.dx}
                y={cy + pos.dy}
                textAnchor={pos.anchor}
                className={`ar-fs-lbl${p.training.full ? "" : " is-partial"}`}
                style={{
                  opacity: dimmed ? 0.32 : 1,
                  fontWeight: isHovered ? 700 : p.training.full ? 600 : 500,
                }}
              >
                {p.model}
              </text>
            );
          })}
        </svg>

        {hovered && hoverPos && (
          <div
            className="viz-tip ar-fs-tip"
            style={{
              left: Math.min(
                Math.max(
                  8,
                  hoverPos.x > W * 0.56 ? hoverPos.x - 262 : hoverPos.x + 14,
                ),
                Math.max(8, W - 256),
              ),
              top: hoverPos.y < 150 ? hoverPos.y + 14 : hoverPos.y - 12,
              transform: hoverPos.y < 150 ? "none" : "translateY(-100%)",
            }}
            role="status"
          >
            <strong>{hovered.model}</strong>
            <span>
              Forecast skill: <b>{hovered.skill.toFixed(2)}</b>{" "}
              <small>
                (90% CI {hovered.skillCi[0].toFixed(2)}–
                {hovered.skillCi[1].toFixed(2)})
              </small>
            </span>
            <span>
              Compute advantage:{" "}
              <b>{fmtMult(hovered.training.multiplier, true)}</b>{" "}
              <small>
                ({hovered.training.n}/{TRAINING_TASKS.length} tasks)
              </small>
            </span>
            <div className="ar-fs-tip-tasks">
              {hovered.training.tasks.map((t) => (
                <div key={t.id}>
                  <span>{t.label}</span>
                  <b>{fmtMult(t.multiplier)}</b>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
