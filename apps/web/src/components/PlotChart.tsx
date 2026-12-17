import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface Props {
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  className?: string;
}

export function PlotChart({ data, layout = {}, className = "h-72 w-full" }: Props) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const mergedLayout = {
      paper_bgcolor: "rgba(15, 23, 42, 0)",
      plot_bgcolor: "rgba(15, 23, 42, 0.55)",
      font: { color: "#e2e8f0", size: 11 },
      margin: { t: 36, r: 18, b: 42, l: 54 },
      xaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155" },
      yaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155" },
      ...layout,
    };
    Plotly.react(el, data, mergedLayout, { responsive: true, displayModeBar: false });
    return () => {
      Plotly.purge(el);
    };
  }, [data, layout]);

  return <div ref={ref} className={className} />;
}
