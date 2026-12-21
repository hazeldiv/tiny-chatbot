"use client";

import { AlertIcon } from "@/components/icons";
import type { EngineStatus } from "@/lib/engine";

interface ModelLoaderProps {
  status: EngineStatus;
  onRetry: () => void;
}

interface ModelLoaderView {
  title: string;
  detail: string;
  note: string | null;
  percent: number | null;
  indeterminate: boolean;
}

function formatMegabytes(bytes: number): string {
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

function formatSpeed(bytesPerSecond: number): string {
  if (bytesPerSecond < 1_000_000) {
    return `${Math.max(0, Math.round(bytesPerSecond / 1_000))} KB/s`;
  }
  return `${(bytesPerSecond / 1_000_000).toFixed(1)} MB/s`;
}

function getView(status: EngineStatus): ModelLoaderView | null {
  switch (status.phase) {
    case "starting":
      return {
        title: "Checking local model",
        detail: "Looking for a saved copy on this device.",
        note: null,
        percent: null,
        indeterminate: true,
      };
    case "downloading": {
      const percent =
        status.totalBytes > 0
          ? Math.min(
              100,
              Math.floor((status.loadedBytes / status.totalBytes) * 100),
            )
          : 0;

      if (status.source === "cache") {
        return {
          title: "Loading saved model",
          detail: `${formatMegabytes(status.loadedBytes)} of ${formatMegabytes(status.totalBytes)} read from this device.`,
          note: null,
          percent,
          indeterminate: false,
        };
      }

      if (status.source === "network") {
        return {
          title: "Downloading model",
          detail: `${formatMegabytes(status.loadedBytes)} of ${formatMegabytes(status.totalBytes)} · ${formatSpeed(status.bytesPerSecond)}`,
          note: "Downloaded once, then loaded from this device.",
          percent,
          indeterminate: false,
        };
      }

      return {
        title: "Loading model",
        detail: "Getting the model files ready.",
        note: null,
        percent,
        indeterminate: false,
      };
    }
    case "preparing":
      return {
        title: "Preparing model",
        detail: "Copying weights to your GPU. Chat will be ready in a moment.",
        note: null,
        percent: null,
        indeterminate: true,
      };
    case "error":
      return {
        title: "Model unavailable",
        detail: status.message,
        note: null,
        percent: null,
        indeterminate: false,
      };
    case "ready":
      return null;
  }
}

export function ModelLoader({ status, onRetry }: ModelLoaderProps) {
  const view = getView(status);
  if (!view) return null;

  const isError = status.phase === "error";

  return (
    <section
      className={`model-loader${isError ? " is-error" : ""}`}
      aria-label="Local model status"
    >
      <div className="model-loader-head">
        <div>
          <p className="model-loader-eyebrow">Local model</p>
          <h2 className="model-loader-title" aria-live="polite">
            {view.title}
          </h2>
        </div>

        {isError ? (
          <span className="model-loader-alert">
            <AlertIcon className="model-loader-alert-icon" />
          </span>
        ) : view.percent !== null ? (
          <span className="model-loader-percent">{view.percent}%</span>
        ) : null}
      </div>

      <p
        className="model-loader-detail"
        role={isError ? "alert" : undefined}
      >
        {view.detail}
      </p>

      {!isError ? (
        <div
          className={`model-progress${view.indeterminate ? " is-indeterminate" : ""}`}
          role="progressbar"
          aria-label={view.title}
          aria-valuemin={view.indeterminate ? undefined : 0}
          aria-valuemax={view.indeterminate ? undefined : 100}
          aria-valuenow={
            view.indeterminate ? undefined : (view.percent ?? 0)
          }
        >
          <span
            className="model-progress-fill"
            style={
              view.indeterminate
                ? undefined
                : { width: `${view.percent ?? 0}%` }
            }
          />
        </div>
      ) : null}

      {view.note ? <p className="model-loader-note">{view.note}</p> : null}

      {isError ? (
        <button type="button" className="model-retry" onClick={onRetry}>
          Try again
        </button>
      ) : null}
    </section>
  );
}
