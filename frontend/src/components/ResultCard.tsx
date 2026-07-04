export interface SearchResult {
  rank: number;
  doc_id: string;
  text: string;
  bm25_score: number;
  vector_score: number;
  rrf_score: number;
}

export function ResultCard({ result }: { result: SearchResult }) {
  return (
    <div className="bg-white p-6 rounded-lg shadow-md mb-4 border border-gray-100">
      <div className="flex justify-between items-start mb-4">
        <div>
          <span className="inline-block bg-blue-100 text-blue-800 text-sm font-semibold px-3 py-1 rounded-full">
            Rank #{result.rank}
          </span>
          <span className="ml-3 text-sm text-gray-500 font-mono">
            Doc ID: {result.doc_id}
          </span>
        </div>
        <div className="flex space-x-2 text-xs font-mono">
          <div className="bg-gray-100 px-2 py-1 rounded">
            BM25: {result.bm25_score.toFixed(4)}
          </div>
          <div className="bg-gray-100 px-2 py-1 rounded">
            Dense: {result.vector_score.toFixed(4)}
          </div>
          <div className="bg-indigo-100 text-indigo-800 px-2 py-1 rounded font-bold">
            RRF: {result.rrf_score.toFixed(4)}
          </div>
        </div>
      </div>
      <p className="text-gray-800 leading-relaxed">
        {result.text}
      </p>
    </div>
  );
}
