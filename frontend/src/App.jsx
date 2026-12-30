import React, { useState, useEffect } from "react";

export default function App() {
  const [transcript, setTranscript] = useState("User: Goal: build cache.\nAssistant: Decided: use Redis.");
  const [budget, setBudget] = useState(250);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);

  const handleRun = async () => {
    setLoading(true);
    try {
      const res = await fetch("/api/compress", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript, budget }),
      });
      const data = await res.json();
      setResults(data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto p-6 font-sans">
      <header className="mb-6 flex justify-between items-center border-b pb-4">
        <h1 className="text-2xl font-bold text-slate-800">ContextBridge — React UI</h1>
        <button
          onClick={handleRun}
          disabled={loading}
          className="px-4 py-2 bg-indigo-600 text-white rounded font-medium disabled:opacity-50"
        >
          {loading ? "Running..." : "Run Compression"}
        </button>
      </header>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div>
          <label className="block text-xs font-bold text-slate-600 uppercase mb-2">Token Budget: {budget}</label>
          <input
            type="range"
            min="50"
            max="1000"
            step="25"
            value={budget}
            onChange={(e) => setBudget(Number(e.target.value))}
            className="w-full mb-4"
          />
          <textarea
            rows="10"
            value={transcript}
            onChange={(e) => setTranscript(e.target.value)}
            className="w-full p-2 border font-mono text-xs rounded"
          />
        </div>
        <div className="border p-4 rounded bg-slate-50">
          <h2 className="font-bold text-slate-800 mb-2">Compressed Context Pack</h2>
          {results ? (
            <pre className="text-xs bg-slate-900 text-white p-3 rounded overflow-auto whitespace-pre-wrap">
              {results.context_pack_markdown}
            </pre>
          ) : (
            <p className="text-slate-400 text-xs">Run compression to view results.</p>
          )}
        </div>
      </div>
    </div>
  );
}
