import React, { useState, useEffect } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';

function Mainpage() {
  const [image, setImage] = useState(null);
  const [prediction, setPrediction] = useState('');
  const [confidence, setConfidence] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    const token = localStorage.getItem('token');
    if (!token) {
      navigate('/login');
    }
  }, [navigate]);

  const handleSubmit = async (e) => {
    e.preventDefault();

    if (!image) {
      setError('Please select an image.');
      return;
    }

    const token = localStorage.getItem('token');

    const formData = new FormData();
    formData.append('image', image);

    setLoading(true);
    setError('');
    setPrediction('');
    setConfidence('');

    try {
      const response = await fetch('http://127.0.0.1:5000/predict', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`
        },
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        setError(data.error || 'Prediction failed');
        return;
      }

      setPrediction(data.prediction);
      setConfidence(data.confidence);
    } catch (err) {
      setError('Server error');
    } finally {
      setLoading(false);
    }
  };

  const handleLogout = () => {
    localStorage.clear();
    navigate('/login');
  };

  return (
    <div
      className="min-h-screen bg-cover bg-center relative"
      style={{
        backgroundImage:
          "url('https://images.unsplash.com/photo-1588776814546-1ffcf47267a5?auto=format&fit=crop&w=1920&q=80')",
      }}
    >

      {/* Overlay */}
      <div className="absolute inset-0 bg-gradient-to-br from-blue-900/40 via-black/30 to-purple-900/40"></div>

      {/* Navbar */}
      <div className="relative flex justify-between items-center px-10 py-5 text-white backdrop-blur-sm bg-white/10 border-b border-white/20">

        <h1 className="text-2xl font-bold tracking-wide">
          🧠 Skin AI Predictor
        </h1>

        <div className="space-x-8 font-medium">

          <button
            onClick={() => navigate('/mainpage')}
            className={`transition ${
              location.pathname === '/mainpage'
                ? 'text-blue-300 font-semibold border-b-2 border-blue-300'
                : 'hover:text-blue-300'
            }`}
          >
            Home
          </button>

          <button
            onClick={() => navigate('/history')}
            className={`transition ${
              location.pathname === '/history'
                ? 'text-blue-300 font-semibold border-b-2 border-blue-300'
                : 'hover:text-blue-300'
            }`}
          >
            History
          </button>

          <button
            onClick={handleLogout}
            className="hover:text-red-400 transition"
          >
            Logout
          </button>

        </div>
      </div>

      {/* Hero Section */}
      <div className="relative flex flex-col items-center justify-center text-white px-6 py-20">

        <h2 className="text-4xl font-bold mb-4 text-center drop-shadow-lg">
          AI Powered Skin Disease Detection
        </h2>

        <p className="text-lg mb-10 text-center max-w-2xl text-gray-100">
          Upload a skin image and let our deep learning model analyze and predict
          possible skin conditions with confidence score.
        </p>

        {/* Glass Card */}
        <div className="bg-white/15 backdrop-blur-md border border-white/20 p-10 rounded-2xl shadow-2xl w-full max-w-md">

          <h3 className="text-xl font-semibold mb-6 text-center">
            Welcome, {localStorage.getItem('user_name')}
          </h3>

          <form onSubmit={handleSubmit} className="space-y-6">

            <input
              type="file"
              accept="image/*"
              onChange={(e) => setImage(e.target.files[0])}
              className="w-full p-3 rounded-lg bg-white/30 text-white file:bg-blue-600 file:text-white file:px-4 file:py-2 file:rounded file:border-0 file:cursor-pointer"
            />

            <button
              type="submit"
              className="w-full bg-blue-600 hover:bg-blue-700 transition duration-300 py-3 rounded-lg font-semibold shadow-lg"
            >
              Predict Now
            </button>

          </form>

          {loading && (
            <p className="text-blue-300 mt-6 text-center animate-pulse">
              🔍 Analyzing image...
            </p>
          )}

          {error && (
            <p className="text-red-400 mt-6 text-center">
              {error}
            </p>
          )}

          {prediction && (
            <div className="mt-8 p-6 bg-blue-600 border border-blue-400 rounded-xl text-white">
              <h3 className="text-center font-semibold mb-3 text-lg">
                🧾 Prediction Result
              </h3>

              <p>
                <strong>Disease:</strong> {prediction}
              </p>

              <p>
                <strong>Confidence:</strong> {confidence}
              </p>
            </div>
          )}

        </div>
      </div>
    </div>
  );
}

export default Mainpage;
