import { useState, useEffect } from 'react';
import { SearchBar } from './components/SearchBar';
import { ResultCard, SearchResult } from './components/ResultCard';
import { MetricsPanel } from './components/MetricsPanel';

function App() {
  const [results, setResults] = useState<SearchResult[]>([]);
  const [latency, setLatency] = useState(0);
  const [isLoading, setIsLoading] = useState(false);
  const [stats, setStats] = useState<any>(null);

  useEffect(() => {
    fetch('http://localhost:8000/api/stats')
      .then(res => res.json())
      .then(data => setStats(data))
      .catch(console.error);
  }, []);

  const handleSearch = async (query: string) => {
    setIsLoading(true);
    try {
      const res = await fetch('http://localhost:8000/api/search', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ query }),
      });
      const data = await res.json();
      setResults(data.results || []);
      setLatency(data.latency_ms || 0);
    } catch (error) {
      console.error('Search error:', error);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-50 py-12 px-4 sm:px-6 lg:px-8">
      <div className="max-w-4xl mx-auto">
        <div className="text-center mb-12">
          <h1 className="text-4xl font-extrabold text-gray-900 tracking-tight mb-2">
            NeuralRank
          </h1>
          <p className="text-lg text-gray-500">
            Phase 1: Hybrid Search with Reciprocal Rank Fusion
          </p>
          {stats && (
            <div className="mt-4 inline-flex items-center px-4 py-2 rounded-full bg-blue-50 text-blue-700 text-sm font-medium">
              Indexing {stats.documents.toLocaleString()} docs • {stats.embedding_model}
            </div>
          )}
        </div>

        <SearchBar onSearch={handleSearch} isLoading={isLoading} />
        
        {results.length > 0 && (
          <MetricsPanel latencyMs={latency} resultCount={results.length} />
        )}

        <div className="space-y-4 max-w-3xl mx-auto">
          {results.map((result) => (
            <ResultCard key={result.doc_id} result={result} />
          ))}
          {results.length === 0 && !isLoading && (
            <div className="text-center text-gray-500 mt-12">
              Enter a query to search the MS MARCO dataset.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
