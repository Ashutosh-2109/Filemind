export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${idx === 0 ? value.toFixed(0) : value.toFixed(2)} ${units[idx]}`;
}

export function formatMtime(mtimeUtc?: string | null, mtimeNs?: number): string {
  if (mtimeUtc) {
    const d = new Date(mtimeUtc);
    if (!Number.isNaN(d.getTime())) {
      return d.toLocaleString();
    }
    return mtimeUtc;
  }
  if (typeof mtimeNs === "number" && mtimeNs > 0) {
    const ms = Math.floor(mtimeNs / 1_000_000);
    return new Date(ms).toLocaleString();
  }
  return "Unknown";
}

export function formatEpoch(epochSec: number | null): string {
  if (!epochSec) return "Not started";
  return new Date(epochSec * 1000).toLocaleTimeString();
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "0.0s";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = Math.round(seconds % 60);
  return `${mins}m ${rem}s`;
}

export function basename(fullPath: string): string {
  const parts = fullPath.split(/[\\/]/);
  return parts[parts.length - 1] || fullPath;
}
