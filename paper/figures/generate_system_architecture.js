"use strict";

// Generate the publication-ready ProDeploy-SDN architecture diagram.

const fs = require("fs");
const path = require("path");
const sharp = require("sharp");

const outputDir = __dirname;
const svgPath = path.join(outputDir, "system-architecture.svg");
const pngPath = path.join(outputDir, "system-architecture.png");

function node({ x, y, width, height, fill, title, lines }) {
  const center = x + width / 2;
  const titleY = y + height * 0.35;
  const detailsY = y + height * 0.65 - ((lines.length - 1) * 22);
  const detailSpans = lines
    .map((line, index) => (
      `<tspan x="${center}" dy="${index === 0 ? 0 : 43}">${line}</tspan>`
    ))
    .join("");

  return `
    <g>
      <rect x="${x}" y="${y}" width="${width}" height="${height}" rx="38"
            fill="${fill}" stroke="#26343b" stroke-width="6"/>
      <text x="${center}" y="${titleY}" class="node-title">${title}</text>
      <text x="${center}" y="${detailsY}" class="node-detail">${detailSpans}</text>
    </g>`;
}

function label({ x, y, width, text }) {
  return `
    <g>
      <rect x="${x - width / 2}" y="${y - 30}" width="${width}" height="60" rx="22"
            fill="#ffffff" stroke="#aebbc1" stroke-width="3"/>
      <text x="${x}" y="${y}" class="signal-label">${text}</text>
    </g>`;
}

const svg = `
<svg xmlns="http://www.w3.org/2000/svg" width="2160" height="1170"
     viewBox="0 0 2160 1170" role="img"
     aria-labelledby="architecture-title architecture-description">
  <title id="architecture-title">ProDeploy-SDN architecture</title>
  <desc id="architecture-description">
    Deployment intent and ONOS telemetry feed an online P-ELM predictor. Forecasts
    and uncertainty feed a predictive planner, which controls deployment execution.
    The selected timing and fan-out return to the CI/CD gate, while new counters and
    delayed labels return to telemetry for chronological test-then-learn updates.
  </desc>
  <defs>
    <marker id="arrowhead" markerWidth="14" markerHeight="14" refX="11" refY="5"
            orient="auto" markerUnits="strokeWidth">
      <path d="M 0 0 L 12 5 L 0 10 z" fill="#405b66"/>
    </marker>
    <style>
      .node-title {
        fill: #14212a;
        font-family: Arial, Helvetica, sans-serif;
        font-size: 48px;
        font-weight: 700;
        text-anchor: middle;
        dominant-baseline: middle;
      }
      .node-detail {
        fill: #26343b;
        font-family: Arial, Helvetica, sans-serif;
        font-size: 31px;
        font-weight: 400;
        text-anchor: middle;
        dominant-baseline: middle;
      }
      .signal-label {
        fill: #26343b;
        font-family: Arial, Helvetica, sans-serif;
        font-size: 36px;
        font-weight: 700;
        text-anchor: middle;
        dominant-baseline: middle;
      }
      .signal-arrow {
        fill: none;
        stroke: #405b66;
        stroke-width: 7;
        stroke-linecap: round;
        stroke-linejoin: round;
        marker-end: url(#arrowhead);
      }
    </style>
  </defs>

  <rect width="2160" height="1170" fill="#ffffff"/>

  ${node({
    x: 50,
    y: 220,
    width: 450,
    height: 260,
    fill: "#e2f0fa",
    title: "CI/CD gate",
    lines: ["Artifact, replicas, rollout", "Deadline, requested fan-out"],
  })}

  ${node({
    x: 50,
    y: 690,
    width: 450,
    height: 260,
    fill: "#e6f3e8",
    title: "ONOS telemetry",
    lines: ["Utilization, RTT, loss", "Capacity, active flows"],
  })}

  ${node({
    x: 770,
    y: 360,
    width: 620,
    height: 430,
    fill: "#fff6d8",
    title: "Online P-ELM",
    lines: [
      "Lagged state + deployment intent",
      "Multi-horizon forecasts",
      "Ensemble uncertainty",
    ],
  })}

  ${node({
    x: 1660,
    y: 220,
    width: 450,
    height: 260,
    fill: "#fbe5ec",
    title: "Predictive planner",
    lines: ["Path, delay, fan-out", "Uncertainty-guarded score"],
  })}

  ${node({
    x: 1660,
    y: 690,
    width: 450,
    height: 260,
    fill: "#ece8f8",
    title: "Execution",
    lines: ["CI/CD timing + fan-out", "Verified ONOS flow rules"],
  })}

  <!-- Forward control and observation signals. -->
  <path class="signal-arrow" d="M 500 350 C 610 350, 675 455, 770 500"/>
  <path class="signal-arrow" d="M 500 820 C 610 820, 675 700, 770 650"/>
  <path class="signal-arrow" d="M 1390 500 C 1485 455, 1550 350, 1660 350"/>
  <path class="signal-arrow" d="M 1885 480 L 1885 690"/>

  ${label({ x: 635, y: 180, width: 330, text: "Deployment intent" })}
  ${label({ x: 610, y: 625, width: 320, text: "Lagged path state" })}
  ${label({ x: 1525, y: 180, width: 420, text: "Forecast + uncertainty" })}
  ${label({ x: 1885, y: 585, width: 290, text: "Approved plan" })}

  <!-- Feedback lanes are routed outside the nodes to avoid label collisions. -->
  <path class="signal-arrow" d="M 1885 220 C 1885 70, 275 70, 275 220"/>
  <path class="signal-arrow" d="M 1885 950 C 1885 1100, 275 1100, 275 950"/>

  ${label({ x: 1080, y: 88, width: 430, text: "Start time + fan-out" })}
  ${label({ x: 1080, y: 1082, width: 490, text: "Counters + delayed labels" })}
</svg>`;

async function main() {
  const normalizedSvg = `${svg
    .trim()
    .split("\n")
    .map((line) => line.trimEnd())
    .join("\n")}\n`;
  fs.writeFileSync(svgPath, normalizedSvg, "utf8");
  await sharp(Buffer.from(normalizedSvg))
    .png({ compressionLevel: 9, adaptiveFiltering: true })
    .toFile(pngPath);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
