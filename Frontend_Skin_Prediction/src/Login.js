import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';

function Login() {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const navigate = useNavigate();

  const handleLogin = async (e) => {
    e.preventDefault();
    setError('');

    try {
      const response = await fetch('http://127.0.0.1:5000/api/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      });

      const result = await response.json();

      if (response.ok) {
        localStorage.setItem('token', result.token);
        localStorage.setItem('user_name', result.user_name);
        navigate('/mainpage');
      } else {
        setError(result.error || 'Invalid credentials');
      }
    } catch (err) {
      setError('Server error');
    }
  };

  return (
    <div
      className="min-h-screen flex items-center justify-center bg-cover bg-center relative"
      style={{
        backgroundImage:
          "url('https://images.unsplash.com/photo-1588776814546-1ffcf47267a5?auto=format&fit=crop&w=1920&q=80')",
      }}
    >
      {/* Overlay */}
      <div className="absolute inset-0 bg-black bg-opacity-50 backdrop-blur-sm"></div>

      {/* Login Card */}
      <div className="relative bg-white/20 backdrop-blur-lg p-8 rounded-2xl max-w-sm w-full text-white shadow-2xl">

        <h2 className="text-3xl font-bold mb-6 text-center tracking-wide">
          Skin Disease Predictor
        </h2>

        <form onSubmit={handleLogin} className="space-y-5">

          <input
            type="email"
            placeholder="Email"
            className="w-full p-3 rounded-lg bg-white/30 placeholder-white text-white focus:outline-none focus:ring-2 focus:ring-blue-400"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            required
          />

          <input
            type="password"
            placeholder="Password"
            className="w-full p-3 rounded-lg bg-white/30 placeholder-white text-white focus:outline-none focus:ring-2 focus:ring-blue-400"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            required
          />

          <button
            type="submit"
            className="w-full bg-blue-600 hover:bg-blue-700 transition py-3 rounded-lg font-semibold shadow-lg"
          >
            Login
          </button>

          {/* ✅ Forgot Password Link */}
          <p
            onClick={() => navigate("/forgot-password")}
            className="text-center text-sm text-blue-300 cursor-pointer hover:underline"
          >
            Forgot Password?
          </p>

        </form>

        {/* Signup Link */}
        <p className="font-bold mt-5 text-sm text-center">
          Don’t have an account?{" "}
          <span
            onClick={() => navigate("/signup")}
            className="text-blue-300 font-bold cursor-pointer hover:underline"
          >
            Sign Up
          </span>
        </p>

        {/* Error Message */}
        {error && (
          <p className="text-red-300 mt-4 text-center">
            {error}
          </p>
        )}

      </div>
    </div>
  );
}

export default Login;
