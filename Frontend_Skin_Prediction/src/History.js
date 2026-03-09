import React, { useEffect, useState } from "react";
import { useNavigate, useLocation } from "react-router-dom";

function History() {

  const [history, setHistory] = useState({});
  const [error, setError] = useState("");

  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {

    const token = localStorage.getItem("token");

    if (!token) {
      navigate("/login");
      return;
    }

    const fetchHistory = async () => {
      try {

        const response = await fetch("http://127.0.0.1:5000/api/history", {
          headers: {
            Authorization: `Bearer ${token}`
          }
        });

        const data = await response.json();

        if (response.ok) {
          setHistory(data);
        } else {
          setError(data.error || "Failed to load history");
        }

      } catch (err) {
        setError("Server error");
      }
    };

    fetchHistory();

  }, [navigate]);

  const handleLogout = () => {
    localStorage.clear();
    navigate('/login');
  };

  return (

    <div className="min-h-screen bg-gradient-to-br from-blue-100 via-white to-purple-100">

      {/* Navbar */}

      <div className="bg-white/70 backdrop-blur-md shadow-md px-10 py-5 flex justify-between items-center">

        <h1 className="text-2xl font-bold text-gray-800">
          🧠 Skin AI Predictor
        </h1>

        <div className="space-x-8 font-medium text-gray-700">

          <button
            onClick={() => navigate('/mainpage')}
            className={`transition ${
              location.pathname === '/mainpage'
                ? 'text-blue-600 font-semibold border-b-2 border-blue-600'
                : 'hover:text-blue-600'
            }`}
          >
            Home
          </button>

          <button
            onClick={() => navigate('/history')}
            className={`transition ${
              location.pathname === '/history'
                ? 'text-blue-600 font-semibold border-b-2 border-blue-600'
                : 'hover:text-blue-600'
            }`}
          >
            History
          </button>

          <button
            onClick={handleLogout}
            className="hover:text-red-500 transition"
          >
            Logout
          </button>

        </div>
      </div>

      {/* Content */}

      <div className="max-w-6xl mx-auto px-6 py-12">

        <h2 className="text-3xl font-bold text-center text-gray-800 mb-10">
          📜 Prediction History
        </h2>

        {error && (
          <p className="text-red-500 text-center mb-6">
            {error}
          </p>
        )}

        {Object.keys(history).length === 0 ? (

          <p className="text-center text-gray-600">
            No history available yet.
          </p>

        ) : (

          Object.entries(history).map(([date, records]) => (

            <div
              key={date}
              className="mb-10 bg-white shadow-xl rounded-2xl p-6 border border-gray-200"
            >

              <h3 className="text-lg font-semibold text-gray-700 border-b pb-3 mb-6">
                📅 {date}
              </h3>

              <ul className="space-y-4">

                {records.map((record) => (

                  <li
                    key={record.prediction_id}
                    className="flex justify-between items-center bg-gray-50 hover:bg-gray-100 transition duration-300 p-4 rounded-xl shadow-sm"
                  >

                    <div className="flex items-center space-x-6">

                      <img
                        src={`data:image/jpeg;base64,${record.image_base64}`}
                        alt="Prediction"
                        className="w-24 h-24 rounded-xl object-cover border shadow"
                      />

                      <div>

                        <p className="text-lg font-semibold text-gray-800">
                          🧠 {record.skin_disease_name}
                        </p>

                        <p className="text-sm text-gray-500">
                          Prediction ID: {record.prediction_id}
                        </p>

                      </div>

                    </div>

                    <div className="text-sm text-gray-500">
                      {new Date(record.prediction_date).toLocaleTimeString()}
                    </div>

                  </li>

                ))}

              </ul>

            </div>

          ))

        )}

      </div>

    </div>

  );
}

export default History;