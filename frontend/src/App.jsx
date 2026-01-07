import { useState } from "react";

function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSubmit = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError(null);

    try {
      const response = await fetch("http://127.0.0.1:8000/recommend", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text }),
      });

      if (!response.ok) {
        throw new Error("API error");
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError("Backend'e bağlanılamadı");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: "40px", fontFamily: "Arial" }}>
      <h1>🎧 VibeMatch</h1>

      <input
        type="text"
        placeholder="How are you feeling?"
        value={text}
        onChange={(e) => setText(e.target.value)}
        style={{
          width: "300px",
          padding: "10px",
          fontSize: "16px",
        }}
      />

      <br /><br />

      <button
        onClick={handleSubmit}
        style={{
          padding: "10px 20px",
          fontSize: "16px",
          cursor: "pointer",
        }}
      >
        Get My Vibe
      </button>

      <br /><br />

      {loading && <p>Analyzing emotion...</p>}
      {error && <p style={{ color: "red" }}>{error}</p>}

      {result && (
        <div>
          <h3>Detected Emotion: 🎭 {result.emotion}</h3>

          <h4>Recommended Playlists:</h4>
          <ul>
            {result.playlists?.map((p, index) => (
              <li key={index}>
                <a
                  href={p.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  style={{ color: "#1DB954", textDecoration: "none" }}
                >
                  🎧 {p.name}
                </a>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default App;
