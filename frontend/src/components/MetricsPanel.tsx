interface MetricsPanelProps {
  latencyMs: number;
  resultCount: number;
}

export function MetricsPanel({ latencyMs, resultCount }: MetricsPanelProps) {
  if (resultCount === 0) return null;

  return (
    <div className="w-full max-w-2xl mx-auto mb-6 flex justify-between items-center text-sm text-gray-600 bg-gray-50 px-4 py-2 rounded-lg border border-gray-200">
      <div>
        <span className="font-semibold text-gray-800">{resultCount}</span> results found
      </div>
      <div className="flex items-center space-x-1">
        <svg className="w-4 h-4 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" /></svg>
        <span>
          Retrieved in <span className="font-semibold text-gray-800">{latencyMs.toFixed(2)} ms</span>
        </span>
      </div>
    </div>
  );
}
