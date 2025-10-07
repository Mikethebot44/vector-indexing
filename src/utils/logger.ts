import type { LoggerKind } from "../types";

export type Logger = { info: (m: unknown) => void; warn: (m: unknown) => void; error: (m: unknown) => void };

export function createLogger(kind: LoggerKind | Logger | undefined): Logger {
  if (!kind || kind === "silent") {
    return { info: () => {}, warn: () => {}, error: () => {} };
  }
  if (typeof kind === "object") return kind;
  if (kind === "json") {
    return {
      info: (m) => process.stdout.write(JSON.stringify({ level: "info", message: m }) + "\n"),
      warn: (m) => process.stdout.write(JSON.stringify({ level: "warn", message: m }) + "\n"),
      error: (m) => process.stderr.write(JSON.stringify({ level: "error", message: m }) + "\n"),
    };
  }
  return {
    info: (m) => process.stdout.write(`[vector-classifier] INFO: ${String(m)}\n`),
    warn: (m) => process.stdout.write(`[vector-classifier] WARN: ${String(m)}\n`),
    error: (m) => process.stderr.write(`[vector-classifier] ERROR: ${String(m)}\n`),
  };
}

